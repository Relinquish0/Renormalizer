# -*- coding: utf-8 -*-

"""Aggregate a completed 1/2/4/6-GPU five-step Krylov probe."""

import argparse
import json
import os

import numpy as np


DISPLAY = {
    "input_asarray": "Input asarray/local copy",
    "hamiltonian_action": "Hamiltonian action (Hv)",
    "alpha_projection_vdot": "Alpha projection (<Hv,v>)",
    "three_term_recurrence": "Three-term recurrence",
    "residual_norm": "Residual norm",
    "basis_normalize_write": "Basis normalize/write",
    "initial_vector_norm": "Initial-vector norm",
    "initial_vector_scale": "Initial-vector normalization",
    "initial_basis_write": "Initial basis write",
    "basis_growth_copy": "Basis growth copy",
    "projected_exponential_matmul": "Projected exponential/reconstruction",
    "convergence_allclose": "Convergence comparison",
}

MPI_HOST_KEYS = (
    "mpi_initial_norm_allreduce",
    "mpi_alpha_allreduce",
    "mpi_beta_allreduce",
    "mpi_convergence_allreduce",
    "mpi_result_allgather",
)


def load(path):
    with open(path) as handle:
        return json.load(handle)


def seconds(stats, key):
    return float(stats.get(key, {}).get("seconds", 0.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--reference",
                        help="Completed reference NPZ (8GPU detailed does not exist)")
    args = parser.parse_args()
    directory = os.path.abspath(args.directory)
    ranks = int(args.ranks)
    if ranks not in (1, 2, 4, 6, 8):
        raise ValueError("expected 1, 2, 4, 6 or 8 ranks")

    profiles = [
        load(os.path.join(directory, "rank%d_krylov_timing.json" % rank))
        for rank in range(ranks)
    ]
    runs = [
        load(os.path.join(directory, "rank%d_run_summary.json" % rank))
        for rank in range(ranks)
    ]
    if any(item.get("status") != "ok" for item in profiles + runs):
        raise RuntimeError("Cannot analyze an unsuccessful MPI Krylov profile")
    nsteps = int(runs[0]["completed_steps"])
    if nsteps != 5 or any(int(run["completed_steps"]) != nsteps for run in runs):
        raise RuntimeError("Expected five completed steps on every rank")

    solver_walls = [
        seconds(profile["host_wall_seconds"], "krylov_solver_inclusive")
        for profile in profiles
    ]
    critical_rank = int(np.argmax(solver_walls))
    profile = profiles[critical_rank]
    device = profile["device_seconds"]
    host = profile["host_wall_seconds"]
    solver = profile["solver"]
    device_total = sum(seconds(device, key) for key in DISPLAY)
    hv = seconds(device, "hamiltonian_action")
    other_device = device_total - hv
    solver_wall = solver_walls[critical_rank]
    non_hv_wall_residual = solver_wall - hv
    mpi_collective_wall = sum(seconds(host, key) for key in MPI_HOST_KEYS)

    components = []
    for key, label in DISPLAY.items():
        value = seconds(device, key)
        components.append(
            {
                "key": key,
                "label": label,
                "seconds": value,
                "seconds_per_step": value / nsteps,
                "percent_of_measured_device": (
                    100.0 * value / device_total if device_total else 0.0
                ),
                "calls": int(device.get(key, {}).get("calls", 0)),
            }
        )
    components.sort(key=lambda item: item["seconds"], reverse=True)

    per_rank = []
    for rank, (rank_profile, run) in enumerate(zip(profiles, runs)):
        rank_device = rank_profile["device_seconds"]
        rank_host = rank_profile["host_wall_seconds"]
        rank_total = sum(seconds(rank_device, key) for key in DISPLAY)
        rank_hv = seconds(rank_device, "hamiltonian_action")
        rank_solver = seconds(rank_host, "krylov_solver_inclusive")
        rank_mpi = sum(seconds(rank_host, key) for key in MPI_HOST_KEYS)
        per_rank.append(
            {
                "rank": rank,
                "local_evolution_seconds": float(run["local_evolution_seconds"]),
                "krylov_solver_inclusive_seconds": rank_solver,
                "measured_krylov_device_seconds": rank_total,
                "hv_device_seconds": rank_hv,
                "other_device_seconds": rank_total - rank_hv,
                "non_hv_krylov_wall_residual_seconds": rank_solver - rank_hv,
                "mpi_collective_wall_seconds": rank_mpi,
                "solver_calls": int(rank_profile["solver"]["calls"]),
                "lanczos_iterations": int(
                    rank_profile["solver"]["lanczos_iterations"]
                ),
            }
        )

    result_path = os.path.join(
        directory, "21x21_%dgpu_5step_krylov_result.npz" % ranks
    )
    measured_data = np.load(result_path)
    measured = measured_data["e_occupations"]
    if not np.isfinite(measured).all() or not np.allclose(measured.sum(1),1.,rtol=0,atol=1e-7):
        raise RuntimeError("Invalid or unnormalized measured populations")
    reference_path = None
    numerical_check = {"status":"not-requested", "measured_final_population_sum":float(measured[-1].sum())}
    reference_report = "未指定外部轨迹；已检查本次轨迹的有限性和占据数归一化，未宣称跨 rank 数的误差比较。"
    if args.reference:
        reference_path = os.path.abspath(args.reference)
        reference_data = np.load(reference_path)
        reference = reference_data["e_occupations"][: measured.shape[0]]
        if not np.allclose(measured_data["time_series"],
                           reference_data["time_series"][:measured.shape[0]],
                           rtol=0, atol=1e-14):
            raise RuntimeError("Reference time grid differs")
        if measured.shape != reference.shape:
            raise RuntimeError(
                "Numerical-reference shape mismatch: %s versus %s"
                % (measured.shape, reference.shape)
            )
        delta = measured - reference
        numerical_check = {
            "reference_path": reference_path,
            "compared_steps_including_initial": int(measured.shape[0]),
            "population_max_abs_error": float(np.max(np.abs(delta))),
            "population_relative_l2_error": float(
                np.linalg.norm(delta) / np.linalg.norm(reference)
            ),
            "measured_final_population_sum": float(measured[-1].sum()),
            "reference_final_population_sum": float(reference[-1].sum()),
        }
        numerical_check['status']='compared'
        reference_report = "与显式指定的基准 %s 比较：最大绝对误差 %.6e，相对 L2 误差 %.6e。" % (reference_path,numerical_check['population_max_abs_error'],numerical_check['population_relative_l2_error'])

    evolution_seconds = max(
        float(run["evolution_seconds_global_max"]) for run in runs
    )
    summary = {
        "status": "ok",
        "mode": "%dgpu-5step-krylov-detail" % ranks,
        "ranks": ranks,
        "nsteps": nsteps,
        "critical_rank": critical_rank,
        "evolution_seconds": evolution_seconds,
        "evolution_seconds_per_step": evolution_seconds / nsteps,
        "krylov_solver_inclusive_seconds": solver_wall,
        "krylov_solver_inclusive_seconds_per_step": solver_wall / nsteps,
        "measured_krylov_device_seconds": device_total,
        "measured_krylov_device_seconds_per_step": device_total / nsteps,
        "hv_device_seconds": hv,
        "hv_device_seconds_per_step": hv / nsteps,
        "hv_percent_of_krylov_inclusive_wall": (
            100.0 * hv / solver_wall if solver_wall else 0.0
        ),
        "non_hv_krylov_wall_residual_seconds": non_hv_wall_residual,
        "non_hv_krylov_wall_residual_seconds_per_step": (
            non_hv_wall_residual / nsteps
        ),
        "other_device_seconds": other_device,
        "other_device_seconds_per_step": other_device / nsteps,
        "hv_percent_of_measured_krylov_device": (
            100.0 * hv / device_total if device_total else 0.0
        ),
        "other_percent_of_measured_krylov_device": (
            100.0 * other_device / device_total if device_total else 0.0
        ),
        "mpi_collective_wall_seconds": mpi_collective_wall,
        "mpi_collective_wall_seconds_per_step": mpi_collective_wall / nsteps,
        "solver_calls": int(solver["calls"]),
        "lanczos_iterations": int(solver["lanczos_iterations"]),
        "mean_iterations_per_solver": (
            float(solver["lanczos_iterations"]) / solver["calls"]
        ),
        "termination_reasons": solver["termination_reasons"],
        "basis_growth_calls": int(solver["basis_growth_calls"]),
        "basis_growth_gib_copied": (
            float(solver["basis_growth_bytes"]) / (1024.0 ** 3)
        ),
        "components": components,
        "per_rank": per_rank,
        "numerical_check": numerical_check,
        "interpretation": {
            "critical_rank": (
                "Parallel ranks run concurrently; the summary uses the rank "
                "with the largest inclusive Krylov wall time and never sums ranks."
            ),
            "hamiltonian_event": (
                "CUDA-stream elapsed interval enclosing the MPI-aware Afunc. "
                "Host-staged MPI inside Afunc can appear as stream idle time."
            ),
            "mpi_non_additivity": (
                "MPI collective host timers are nested in Krylov and must not "
                "be added to inclusive Krylov wall time."
            ),
        },
    }
    with open(os.path.join(directory, "krylov_timing_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    component_rows = [
        "| %s | %d | %.6f | %.6f | %.3f%% |"
        % (
            item["label"], item["calls"], item["seconds"],
            item["seconds_per_step"], item["percent_of_measured_device"],
        )
        for item in components
    ]
    rank_rows = [
        "| {rank} | {local_evolution_seconds:.3f} | "
        "{krylov_solver_inclusive_seconds:.3f} | "
        "{hv_device_seconds:.3f} | "
        "{non_hv_krylov_wall_residual_seconds:.3f} | "
        "{other_device_seconds:.3f} | "
        "{mpi_collective_wall_seconds:.3f} |".format(**item)
        for item in per_rank
    ]
    report = """# 21×21 {ranks}GPU Krylov 内部耗时实测（5 steps）

## 核心结果

- 全演化 wall time：{evolution:.6f} s，平均 {evolution_step:.6f} s/step。
- 关键 rank：{critical_rank}；Krylov inclusive wall time：{solver_wall:.6f} s，平均 {solver_step:.6f} s/step。
- Krylov CUDA-event 区间总计：{device:.6f} s，平均 {device_step:.6f} s/step。
- **Hamiltonian action (Hv)：{hv:.6f} s，占 {hv_pct:.3f}%。**
- **Krylov other：{other:.6f} s，占 {other_pct:.3f}%。**
- 以 Krylov inclusive wall time 为总口径，Hv interval 占 {hv_wall_pct:.3f}%；扣除 Hv 后的 `Krylov other` wall residual 为 {non_hv_wall:.6f} s（{non_hv_wall_step:.6f} s/step）。
- 已单独记录的 MPI collective host wall time：{mpi:.6f} s（{mpi_step:.6f} s/step）；该时间嵌套在 Krylov 内，不能再与 inclusive wall time 相加。
- Krylov 调用 {calls} 次，Lanczos 迭代 {iterations} 次，平均 {mean_iterations:.6f} 次/调用。
- {reference_report}

## 关键 rank 的 CUDA 区间细分

| 成分 | 调用数 | 5 steps 总计 (s) | s/step | 占比 |
|---|---:|---:|---:|---:|
{component_rows}

## 各 rank 计时

| rank | evolution (s) | Krylov inclusive (s) | Hv interval (s) | non-Hv wall residual (s) | other device (s) | MPI collectives (s) |
|---:|---:|---:|---:|---:|---:|---:|
{rank_rows}

## 计时口径

探针没有在 Krylov 热循环中增加 CUDA `synchronize()`、MPI barrier、日志或文件 I/O。CUDA event 只在算法原有的 alpha/beta/allclose 标量同步点后读取。多卡 Hv event 包围 MPI-aware `Afunc`；当 host-staged MPI 使 stream 暂时空闲时，这段间隔会体现在 Hv elapsed interval 中，因而它表示 Hv 的端到端关键区间，不是单纯 kernel 时间。
""".format(
        ranks=ranks,
        evolution=evolution_seconds,
        evolution_step=evolution_seconds / nsteps,
        critical_rank=critical_rank,
        solver_wall=solver_wall,
        solver_step=solver_wall / nsteps,
        device=device_total,
        device_step=device_total / nsteps,
        hv=hv,
        hv_pct=summary["hv_percent_of_measured_krylov_device"],
        hv_wall_pct=summary["hv_percent_of_krylov_inclusive_wall"],
        non_hv_wall=non_hv_wall_residual,
        non_hv_wall_step=non_hv_wall_residual / nsteps,
        other=other_device,
        other_pct=summary["other_percent_of_measured_krylov_device"],
        mpi=mpi_collective_wall,
        mpi_step=mpi_collective_wall / nsteps,
        calls=solver["calls"],
        iterations=solver["lanczos_iterations"],
        mean_iterations=summary["mean_iterations_per_solver"],
        reference_path=reference_path, reference_report=reference_report,
        component_rows="\n".join(component_rows),
        rank_rows="\n".join(rank_rows),
    )
    with open(os.path.join(directory, "krylov_timing_report.md"), "w") as handle:
        handle.write(report)
    print(report)


if __name__ == "__main__":
    main()
