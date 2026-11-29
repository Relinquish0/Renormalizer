"""Boundary-only host-memory diagnostics; no threads or inner-loop sampling."""

import json
import os
import resource
import time
from pathlib import Path


def cgroup_memory():
    """Read this process's cgroup and parents, including the job limit."""
    result = {}
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if controllers == "":
            root = Path("/sys/fs/cgroup")
            names = ("memory.current", "memory.peak", "memory.max", "memory.events")
        elif "memory" in controllers.split(","):
            root = Path("/sys/fs/cgroup/memory")
            names = ("memory.usage_in_bytes", "memory.max_usage_in_bytes",
                     "memory.limit_in_bytes", "memory.failcnt")
        else:
            continue
        path = root / relative.lstrip("/")
        while path != root and root in path.parents:
            values = {}
            for name in names:
                try:
                    values[name] = (path / name).read_text().strip()
                except OSError:
                    pass
            if values:
                result[str(path)] = values
            path = path.parent
    return result


class MemoryCheckpoints:
    def __init__(self, output_dir, rank, owned):
        self.path = Path(output_dir) / ("rank%d_memory.jsonl" % rank)
        self.rank = rank
        self.owned = set(owned)
        self.elapsed_seconds = 0.0
        self.step = 0

    def __call__(self, label, state=None, **extra):
        started = time.perf_counter()
        rss = int(Path("/proc/self/statm").read_text().split()[1])
        record = {
            "rank": self.rank, "step": self.step, "phase": label,
            "timestamp_unix": time.time(),
            "rss_gib": rss * os.sysconf("SC_PAGE_SIZE") / 1024**3,
            "maxrss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        }
        if self.rank == 0:
            record["cgroup"] = cgroup_memory()
        if state is not None:
            sizes = {"owned": 0, "ghost": 0}
            rows = {"owned": 0, "ghost": 0}
            for alpha, row in enumerate(state.msmps):
                if row is None:
                    continue
                kind = "owned" if alpha in self.owned else "ghost"
                rows[kind] += 1
                sizes[kind] += sum(matrix.array.nbytes for matrix in row)
            record["mps_bytes"] = sizes
            record["mps_rows"] = rows
        record.update(extra)
        with self.path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.elapsed_seconds += time.perf_counter() - started
