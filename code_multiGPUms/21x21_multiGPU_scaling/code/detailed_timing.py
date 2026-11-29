"""Boundary-safe host wall-clock timers for the no-copy TDVP sweep.

Adapted from the compatible CPU timing helper: GPU execution intervals are
measured separately by the bundled Krylov probes. The original historical
results_10steps_detailed source is unavailable in the recorded source tree."""

import copy
import functools
import json
import os
import time


class DetailedTimer:
    def __init__(self, output_path, metadata=None):
        self.output_path = output_path
        self.metadata = dict(metadata or {})
        self.stats = {}
        self.steps = []
        self.status = "created"
        self.error = None
        self._baseline = {}
        self._started_ns = None
        self._restorers = []

    def add(self, label, seconds, calls=1):
        entry = self.stats.setdefault(label, {"calls": 0, "seconds": 0.0})
        entry["calls"] += int(calls)
        entry["seconds"] += float(seconds)

    def measure(self, label, function, *args, **kwargs):
        started_ns = time.perf_counter_ns()
        try:
            return function(*args, **kwargs)
        finally:
            self.add(label, (time.perf_counter_ns() - started_ns) * 1e-9)

    def patch_attr(self, owner, name, label):
        original = getattr(owner, name)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            return self.measure(label, original, *args, **kwargs)

        setattr(owner, name, wrapped)
        self._restorers.append((owner, name, original))

    def install(self, ms_model, mps_class, environ_class, sweep_module, mpi=False):
        self.patch_attr(environ_class, "GetLR", "sweep/incremental-environment-update")
        self.patch_attr(mps_class, "ms_normalize", "post/normalize-state-scale")
        self.patch_attr(type(ms_model), "_rescale_environ_cache_after_normalize",
                        "post/environment-cache-rescale")
        self.patch_attr(sweep_module, "tensordot", "sweep/neighbor-tensor-update")
        if mpi:
            self.patch_attr(sweep_module, "_sync_ghost_site", "sweep/ghost-state-sync")
        self.status = "running"

    def start_evolution(self):
        self._baseline = copy.deepcopy(self.stats)
        self._started_ns = time.perf_counter_ns()

    def finish_step(self, step):
        now_ns = time.perf_counter_ns()
        delta = {}
        for label in sorted(set(self.stats) | set(self._baseline)):
            old = self._baseline.get(label, {"calls": 0, "seconds": 0.0})
            current = self.stats.get(label, {"calls": 0, "seconds": 0.0})
            delta[label] = {
                "calls": current["calls"] - old["calls"],
                "seconds": current["seconds"] - old["seconds"],
            }
        self.steps.append({
            "step": int(step),
            "wall_seconds": (now_ns - self._started_ns) * 1e-9,
            "categories": delta,
        })
        self._baseline = copy.deepcopy(self.stats)
        self._started_ns = now_ns

    def dump(self, status=None, error=None):
        if status is not None:
            self.status = status
        if error is not None:
            self.error = error
        output = {
            "metadata": self.metadata, "status": self.status,
            "error": self.error, "totals": self.stats,
            "steps": self.steps,
            "notes": ["Synchronous CPU wall-clock timers; no hot-loop I/O or MPI barrier."],
        }
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        temporary = self.output_path + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(output, handle, indent=2, sort_keys=True)
        os.replace(temporary, self.output_path)

    def restore(self):
        while self._restorers:
            owner, name, original = self._restorers.pop()
            setattr(owner, name, original)
