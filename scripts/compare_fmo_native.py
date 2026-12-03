"""Validate and summarize a completed paired FMO benchmark directory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(root, require_all_native=False, expected_chi=64):
    reports = {
        mode: json.loads((root / mode / "result.json").read_text()) for mode in ("python", "native")
    }
    reference, native = reports["python"], reports["native"]
    all_native = (
        native.get("reference_startup_steps") == 0
        and native.get("executed_reference_steps") == 0
        and native.get("executed_native_steps") == 250
        and native.get("python_evolution_guard") is True
    )
    if require_all_native and not all_native:
        raise ValueError(
            "Full-native acceptance requires 250 native steps, zero Python steps, and the Python evolution guard"
        )
    for key in ("chi", "steps", "dt", "sites", "example_sha256", "initial_sha256", "gpu"):
        if reference[key] != native[key]:
            raise ValueError("Benchmark conditions differ: " + key)
    if (reference["chi"], reference["steps"], reference["dt"], reference["sites"]) != (
        expected_chi,
        250,
        160,
        252,
    ):
        raise ValueError("Final comparison requires the requested chi and the full original FMO protocol")
    trajectory = {mode: np.load(root / mode / "trajectory.npz") for mode in reports}
    errors = {}
    # Tolerances fixed before examining the full trajectory.
    tolerances = dict(
        energy=(1e-6, 1e-9), electron=(1e-6, 1e-8), phonon=(1e-6, 1e-8), entropy=(1e-6, 1e-8)
    )
    np.testing.assert_array_equal(trajectory["python"]["time"], np.arange(251) * 160)
    np.testing.assert_array_equal(trajectory["native"]["time"], trajectory["python"]["time"])
    failures = []
    for key, (rtol, atol) in tolerances.items():
        a, b = trajectory["python"][key], trajectory["native"][key]
        if a.shape != b.shape or a.shape[0] != 251:
            raise ValueError("Incomplete trajectory: " + key)
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        passed = finite and bool(np.allclose(a, b, rtol=rtol, atol=atol))
        errors[key] = dict(
            shape=list(a.shape),
            max_abs=float(np.max(np.abs(a - b))),
            relative_l2=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-300)),
            rtol=rtol,
            atol=atol,
            passed=passed,
        )
        if not passed:
            failures.append(key)
    state_error = native["final_difference_qr_norm"]
    if not np.isfinite(state_error) or state_error > 1e-6:
        failures.append("final_state")
    for mode, result in reports.items():
        if len(result["evolution_seconds"]) != 250 or len(result["observation_seconds"]) != 251:
            raise ValueError("Incomplete timing samples: " + mode)
        if not np.isfinite(result["final_norm"]) or abs(result["final_norm"] - 1) > 1e-10:
            failures.append(mode + "_norm")
    timing = {}
    for mode, result in reports.items():
        timing[mode] = dict(
            propagation_seconds=float(sum(result["evolution_seconds"])),
            observations_seconds=float(sum(result["observation_seconds"][1:])),
            output_seconds=float(sum(result["dump_seconds"])),
            full_workload_seconds=result["full_evolution_workload_seconds"],
            initialization_seconds=result["initialization_seconds"],
            native_import_seconds=result.get("native_import_seconds", 0),
            propagation_step_median=float(np.median(result["evolution_seconds"])),
        )
    checksums = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for mode in reports
        for path in (root / mode / "result.json", root / mode / "trajectory.npz")
    }
    tensor_comparison = dict(
        identical_sites=0, maximum_entry_error=0.0, matching_bond_labels=True, matching_shapes=True
    )
    with np.load(root / "python" / "final.npz") as a, np.load(root / "native" / "final.npz") as b:
        nsites = int(a["nsites"])
        if nsites != int(b["nsites"]):
            raise ValueError("Final state site count differs")
        for i in range(nsites):
            x, y = a["mt_%d" % i], b["mt_%d" % i]
            if x.shape != y.shape:
                tensor_comparison["matching_shapes"] = False
                continue
            tensor_comparison["identical_sites"] += int(np.array_equal(x, y))
            tensor_comparison["maximum_entry_error"] = max(
                tensor_comparison["maximum_entry_error"], float(np.max(np.abs(x - y)))
            )
        tensor_comparison["matching_bond_labels"] = all(
            np.array_equal(a["subqn_%d" % i], b["subqn_%d" % i]) for i in range(nsites + 1)
        )
    summary = dict(
        complete=True,
        numerical_passed=not failures,
        all_native_execution=all_native,
        failures=failures,
        native_reference_startup_steps=native.get("reference_startup_steps", 0),
        executed_native_steps=native.get("executed_native_steps", native["steps"]),
        steps=250,
        chi=expected_chi,
        gpu=reference["gpu"],
        timings=timing,
        propagation_speedup=timing["python"]["propagation_seconds"]
        / timing["native"]["propagation_seconds"],
        full_workload_speedup=timing["python"]["full_workload_seconds"]
        / timing["native"]["full_workload_seconds"],
        trajectory_errors=errors,
        final_tensor_comparison=tensor_comparison,
        final_state_qr_difference=state_error,
        state_difference_atol=1e-6,
        hermiticity_witness=native["mpo_hermiticity_witness"],
        source_commits={mode: value["source_commit"] for mode, value in reports.items()},
        artifact_sha256=checksums,
    )
    (root / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--require-all-native", action="store_true")
    parser.add_argument("--expected-chi", type=int, choices=[32, 64, 128], default=64)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.directory, args.require_all_native, args.expected_chi) else 1)
