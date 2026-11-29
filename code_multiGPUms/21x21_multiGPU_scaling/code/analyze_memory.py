"""Report boundary memory checkpoints after a finished 1/2/4/6-GPU run."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args()
    directory = Path(args.directory).resolve()
    ranks = args.ranks
    if ranks not in (1, 2, 4, 6, 8):
        raise ValueError("expected 1, 2, 4, 6 or 8 ranks")
    records = [[json.loads(line) for line in
                (directory / ("rank%d_memory.jsonl" % r)).read_text().splitlines()]
               for r in range(ranks)]
    runs = [json.loads((directory / ("rank%d_run_summary.json" % r)).read_text())
            for r in range(ranks)]
    if any(r.get("status") != "ok" or r.get("completed_steps") != 5 for r in runs):
        raise RuntimeError("Successful five-step run summaries are required")
    phases = []
    for point in records[0]:
        phase, step = point["phase"], point["step"]
        peers = [next(p for p in rank if p["phase"] == phase and p["step"] == step)
                 for rank in records]
        phases.append({
            "phase": phase, "step": step,
            "sum_boundary_rss_gib": sum(p["rss_gib"] for p in peers),
            "max_rank_rss_gib": max(p["rss_gib"] for p in peers),
            "sum_mps_owned_gib": sum(p.get("mps_bytes", {}).get("owned", 0)
                                     for p in peers) / 1024**3,
            "sum_mps_ghost_gib": sum(p.get("mps_bytes", {}).get("ghost", 0)
                                     for p in peers) / 1024**3,
        })
    rank_peak_sum = sum(max(p["maxrss_gib"] for p in rank) for rank in records)
    result = {
        "status": "ok", "ranks": ranks, "phases": phases,
        "sum_rank_high_water_rss_gib": rank_peak_sum,
        "rank_high_water_is_not_simultaneous": True,
        "rank0_cgroup_records": [p for p in records[0] if p.get("cgroup")],
        "memory_probe_seconds_per_rank": [r["memory_checkpoint_seconds"] for r in runs],
        "measurement_note": "Boundary RSS is not a synchronized node-wide sample",
    }
    (directory / "memory_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    rows = [
        "| %s | %d | %.3f | %.3f | %.3f | %.3f |" %
        (p["phase"], p["step"], p["sum_boundary_rss_gib"],
         p["max_rank_rss_gib"], p["sum_mps_owned_gib"], p["sum_mps_ghost_gib"])
        for p in phases
    ]
    report = (
        "# %dGPU 原地 TDVP 主机内存\n\n" % ranks +
        "所有 rank 已完成 5 步。步骤边界采样未加入 MPI barrier，"
        "RSS 合计是同一阶段各 rank 的近似对齐值；各 rank 高水位之和"
        "不是同时刻全作业峰值。cgroup 原始峰值与 OOM 事件另存 JSON。\n\n"
        "| 阶段 | step | RSS 合计 GiB | 最大 rank GiB | owned MPS GiB | ghost MPS GiB |\n"
        "|---|---:|---:|---:|---:|---:|\n" + "\n".join(rows) +
        "\n\n各 rank RSS 高水位之和：%.3f GiB。\n\n" % rank_peak_sum +
        "完整 Krylov 与 Hv 计时见 krylov_timing_report.md。\n"
    )
    (directory / "memory_report.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
