"""Run the original FMO example at a selected chi, instrumented at public boundaries.

Use this same script with an isolated baseline interpreter and the core interpreter.
The baseline writes a frozen initial MPS, which the core run reads. No coupling,
time-step, phonon truncation, observable or convergence setting is changed.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import renormalizer
from renormalizer import Mps, Mpo
from renormalizer.mps.backend import backend, USE_GPU
import renormalizer.transport as transport


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=["python", "native"], required=True)
parser.add_argument("--example", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--initial", type=Path, required=True)
parser.add_argument("--steps", type=int, default=250)
parser.add_argument("--chi", type=int, choices=[32, 64, 128], default=64)
parser.add_argument(
    "--reference-startup-steps",
    type=int,
    default=0,
    help="Explicit compatibility experiment: retain initial steps in Python",
)
args = parser.parse_args()
if not 0 <= args.reference_startup_steps <= args.steps:
    parser.error("reference startup steps must be between zero and the step count")
args.output.mkdir(parents=True, exist_ok=True)
args.example = args.example.resolve()
args.output = args.output.resolve()
args.initial = args.initial.resolve()
if not USE_GPU:
    raise RuntimeError("FMO comparison requires an allocated GPU")
import cupy as cp

if cp.cuda.runtime.getDeviceCount() != 1:
    raise RuntimeError("FMO comparison must expose exactly one GPU")
properties = cp.cuda.runtime.getDeviceProperties(0)
if b"V100" not in properties["name"]:
    raise RuntimeError("FMO comparison requires V100")

report = dict(
    mode=args.mode,
    chi=args.chi,
    steps=args.steps,
    dt=160,
    reference_startup_steps=args.reference_startup_steps,
    executed_reference_steps=0,
    executed_native_steps=0,
    arithmetic=os.environ.get("RENO_NATIVE_ARITHMETIC", "standard")
    if args.mode == "native"
    else "python",
    source=renormalizer.__file__,
    gpu=properties["name"].decode(),
    source_commit=subprocess.check_output(
        ["git", "-C", str(Path(renormalizer.__file__).parents[1]), "rev-parse", "HEAD"], text=True
    ).strip(),
    example_sha256=hashlib.sha256(args.example.read_bytes()).hexdigest(),
    evolution_seconds=[],
    observation_seconds=[],
    dump_seconds=[],
)
OriginalDynamics = transport.ChargeDiffusionDynamics


def sync():
    backend.sync()


class TimedDynamics(OriginalDynamics):
    def __init__(self, *a, **kw):
        sync()
        start = time.perf_counter()
        self.native = None
        super().__init__(*a, **kw)
        sync()
        report["initialization_seconds"] = time.perf_counter() - start
        report["sites"] = len(self.latest_mps)
        report["max_bond"] = max(self.latest_mps.bond_dims)
        if args.mode == "native" and args.reference_startup_steps == 0:
            self.start_native()
        # A product-state matrix element of the actual full MPO is a witness.
        # Vacuum phonons leave off-diagonal electronic transfer elements intact.
        start = time.perf_counter()
        gs = Mps.ground_state(self.model, max_entangled=False)
        p = Mpo.onsite(self.model, r"a^\dagger", dof_set={4}).apply(gs)
        q = Mpo.onsite(self.model, r"a^\dagger", dof_set={6}).apply(gs)
        pq = q.expectation(self.mpo, self_conj=p.conj())
        qp = p.expectation(self.mpo, self_conj=q.conj())
        report["mpo_hermiticity_witness"] = {
            "sites": [4, 6],
            "H_pq": [complex(pq).real, complex(pq).imag],
            "H_qp": [complex(qp).real, complex(qp).imag],
            "absolute_defect": float(abs(pq - np.conj(qp))),
        }
        sync()
        report["hermiticity_check_seconds"] = time.perf_counter() - start

    def start_native(self):
        from renormalizer._core.engine import NativeMps
        from renormalizer._core import engine

        start = time.perf_counter()
        self.native = NativeMps.from_python(self.latest_mps, self.mpo, 0)
        self.native.context.synchronize()
        report["native_import_seconds"] = time.perf_counter() - start
        report["reference_plan_count"] = getattr(self.native, "reference_plan_count", 0)
        report["reference_arithmetic_flags"] = self.native.context.reference_flags
        report["native_binary_sha256"] = hashlib.sha256(
            Path(engine.native.__file__).read_bytes()
        ).hexdigest()

        # A benchmark step must not silently return to Python TDVP after handoff.
        def forbidden_python_evolution(*a, **kw):
            raise RuntimeError("Python TDVP/Krylov called during the native benchmark phase")

        import renormalizer.mps.mps as mps_module

        Mps.evolve = forbidden_python_evolution
        mps_module.expm_krylov = forbidden_python_evolution
        report["python_evolution_guard"] = True

    def init_mps(self):
        state = super().init_mps()
        if args.mode == "python":
            if args.initial.exists():
                raise FileExistsError(
                    "Use a new output directory; baseline checkpoint already exists"
                )
            state.dump(str(args.initial))
        # Both routes reload: NPZ preserves values, but a noncontiguous original
        # tensor may acquire a new layout on load. Match that boundary as well.
        state = Mps.load(self.model, str(args.initial))
        state.qn = [np.asarray(q, dtype=int) for q in state.qn]
        state.evolve_config = self.evolve_config
        state.compress_config = self.compress_config
        report["initial_reloaded"] = True
        report["initial_sha256"] = hashlib.sha256(args.initial.read_bytes()).hexdigest()
        return state

    def evolve_single_step(self, dt):
        sync()
        start = time.perf_counter()
        if (
            args.mode == "native"
            and self.native is None
            and len(report["evolution_seconds"]) >= args.reference_startup_steps
        ):
            self.start_native()
        if self.native is None:
            state = super().evolve_single_step(dt)
            report["executed_reference_steps"] += 1
        else:
            self.native.step(dt)
            state = self.native.to_python()
            report["executed_native_steps"] += 1
        sync()
        report["evolution_seconds"].append(time.perf_counter() - start)
        return state

    def process_mps(self, state):
        sync()
        start = time.perf_counter()
        super().process_mps(state)
        sync()
        report["observation_seconds"].append(time.perf_counter() - start)

    def dump_dict(self, *a, **kw):
        start = time.perf_counter()
        result = super().dump_dict(*a, **kw)
        report["dump_seconds"].append(time.perf_counter() - start)
        (args.output / "progress.json").write_text(json.dumps(report, indent=2))
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "step": len(report["evolution_seconds"]),
                    "evolution_seconds": report["evolution_seconds"][-1],
                }
            ),
            flush=True,
        )
        return result

    def evolve(self, **kw):
        self.dump_dir = str(args.output)
        sync()
        start = time.perf_counter()
        result = super().evolve(evolve_dt=160, nsteps=args.steps)
        sync()
        report["full_evolution_workload_seconds"] = time.perf_counter() - start
        self.latest_mps.dump(str(args.output / "final.npz"))
        np.savez(
            args.output / "trajectory.npz",
            time=self.evolve_times,
            energy=self.energies,
            electron=self.e_occupations_array,
            phonon=self.ph_occupations_array,
            entropy=self.bond_vn_entropy_array,
        )
        report["final_norm"] = float(self.latest_mps.mp_norm)
        if self.native is not None:
            report["native_memory"] = self.native.context.stats
            reference = args.output.parent / "python" / "final.npz"
            if reference.exists():
                ref = Mps.load(self.model, str(reference))
                overlap = self.latest_mps.conj().dot(ref)
                report["final_overlap"] = [float(overlap.real), float(overlap.imag)]
                report["final_state_distance"] = float(
                    np.sqrt(
                        max(0, self.latest_mps.mp_norm**2 + ref.mp_norm**2 - 2 * overlap.real)
                    )
                )
                # Direct-sum subtraction followed by QR avoids cancellation in 2-2*overlap.
                difference = self.latest_mps.add(ref.scale(-1))
                difference.canonicalise()
                report["final_difference_qr_norm"] = float(difference.mp_norm)
        (args.output / "result.json").write_text(json.dumps(report, indent=2))
        return result


transport.ChargeDiffusionDynamics = TimedDynamics
tree = ast.parse(args.example.read_text())
for node in ast.walk(tree):
    if isinstance(node, ast.keyword) and node.arg == "max_bonddim":
        if not isinstance(node.value, ast.Constant) or node.value.value != 32:
            raise RuntimeError("Unexpected example bond dimension")
        node.value.value = args.chi
os.chdir(args.example.parent)
start = time.perf_counter()
exec(
    compile(tree, str(args.example), "exec"),
    {"__name__": "__main__", "__file__": str(args.example)},
)
report["instrumented_total_seconds"] = time.perf_counter() - start
(args.output / "result.json").write_text(json.dumps(report, indent=2))
