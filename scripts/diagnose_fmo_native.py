"""Separate one-step backend error from amplification along the FMO trajectory."""
import argparse
import ast
import json
import os
from pathlib import Path
import time

import renormalizer
import numpy as np
from renormalizer import Mps
from renormalizer._core.engine import NativeMps
from renormalizer.mps.backend import backend
import renormalizer.mps.mps as mps_module
import renormalizer.transport as transport

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--example", type=Path, required=True)
parser.add_argument("--initial", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--steps", type=int, default=60)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
initial_path = args.initial.resolve()
example = args.example.resolve()
Original = transport.ChargeDiffusionDynamics


class Frozen(Original):
    def init_mps(self):
        super().init_mps()
        state = Mps.load(self.model, str(initial_path))
        state.qn = [np.asarray(q, dtype=int) for q in state.qn]
        state.evolve_config = self.evolve_config
        state.compress_config = self.compress_config
        return state

    def process_mps(self, state):
        pass

    def evolve(self, **kw):
        return self


transport.ChargeDiffusionDynamics = Frozen
tree = ast.parse(example.read_text())
for node in ast.walk(tree):
    if isinstance(node, ast.keyword) and node.arg == "max_bonddim":
        node.value.value = 64
os.chdir(example.parent)
scope = {"__name__": "__main__", "__file__": str(example)}
exec(compile(tree, str(example), "exec"), scope)
job = scope["ct"]
reference = job.latest_mps.to_complex()
native = NativeMps.from_python(reference, job.mpo, 0)
perturbed = reference.copy()
# Add a 1e-14 orthogonal perturbation to an allowed, initially populated entry.
site = perturbed[perturbed.qnidx].array.copy()
nonzero = np.flatnonzero(np.abs(site.ravel()) > 0)
index = np.unravel_index(nonzero[np.argmin(np.abs(site.ravel()[nonzero]))], site.shape)
site[index] += 1e-14 * (1 + 1j) / np.sqrt(2)
perturbed[perturbed.qnidx] = site
perturbed.normalize("mps_only")


def difference(a, b):
    delta = a.add(b.scale(-1))
    delta.canonicalise()
    return float(delta.mp_norm)


records = [dict(step=0, reference_perturbation_error=difference(reference, perturbed))]
reference_iterations = []
original_krylov = mps_module.expm_krylov


def tracked(*a, **kw):
    value, n = original_krylov(*a, **kw)
    reference_iterations.append(int(n))
    return value, n


mps_module.expm_krylov = tracked
checks = {1, 2, 5, 10, 20, 30, 40, 50, 60}
for step in range(1, args.steps + 1):
    start = time.perf_counter()
    fresh = NativeMps.from_python(reference, job.mpo, 0) if step in checks else None
    reference_iterations.clear()
    reference = reference.evolve(job.mpo, 160)
    ref_steps = list(reference_iterations)
    native.step(160)
    out = native.to_python()
    perturbed = perturbed.evolve(job.mpo, 160)
    record = dict(
        step=step,
        iteration_mismatches=int(
            np.count_nonzero(np.array(ref_steps) != np.array(native.state.last_iterations))
        ),
    )
    if fresh is not None:
        fresh.step(160)
        record.update(
            one_step_error=difference(reference, fresh.to_python()),
            trajectory_error=difference(reference, out),
            reference_perturbation_error=difference(reference, perturbed),
            fresh_iteration_mismatches=int(
                np.count_nonzero(np.array(ref_steps) != np.array(fresh.state.last_iterations))
            ),
        )
        record["identical_sites"] = sum(
            np.array_equal(a.array, b.array) for a, b in zip(reference, out)
        )
        record["max_site_error"] = float(
            max(np.max(np.abs(a.array - b.array)) for a, b in zip(reference, out))
        )
        if step == 1:
            record["self_difference_floor"] = difference(reference, reference.copy())
            from renormalizer.mps.backend import xp

            probe = np.arange(24).reshape(6, 4).T.reshape(4, 2, 3)
            record["host_view_strides"] = list(probe.strides)
            record["device_copy_strides"] = list(xp.asarray(probe).strides)
        reference.dump(str(args.output / ("reference-%d.npz" % step)))
    record["seconds"] = time.perf_counter() - start
    records.append(record)
    (args.output / "diagnostic.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(record), flush=True)
