# -*- coding: utf-8 -*-
"""Low-overhead timing and memory profiler for the P3HT multiset-TTNS sweep.

The profiler deliberately adds no CUDA synchronisation in the hot path.  Wall
times therefore have the same asynchronous-CUDA caveat as the production log;
the complete TDVP-step time is bounded by MPI barriers in the driver and is the
quantity used for strong scaling.
"""

import contextlib
import copy
import functools
import json
import os
import resource
import threading
import time


GIB = 1024.0 ** 3


def _rss_gib():
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0 ** 2
    except OSError:
        pass
    return 0.0


def _memory_values():
    values = {
        "host_rss_gib": _rss_gib(),
        "host_maxrss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2,
        "gpu_pool_used_gib": 0.0,
        "gpu_pool_total_gib": 0.0,
        "gpu_device_used_gib": 0.0,
        "gpu_device_total_gib": 0.0,
    }
    try:
        import cupy

        gpu = int(os.environ.get("RENO_GPU", "0"))
        with cupy.cuda.Device(gpu):
            pool = cupy.get_default_memory_pool()
            free, total = cupy.cuda.runtime.memGetInfo()
            values.update(
                gpu_pool_used_gib=pool.used_bytes() / GIB,
                gpu_pool_total_gib=pool.total_bytes() / GIB,
                gpu_device_used_gib=(total - free) / GIB,
                gpu_device_total_gib=total / GIB,
            )
    except Exception:
        pass
    return values


class ScalingProfiler:
    MEMORY_KEYS = tuple(_memory_values())

    def __init__(self, output_path, metadata=None, sample_interval=0.25):
        self.output_path = output_path
        self.metadata = dict(metadata or {})
        self.metadata.update(pid=os.getpid(), hostname=os.uname().nodename)
        self.sample_interval = float(sample_interval)
        self.modules = {}
        self.global_peak = {key: 0.0 for key in self.MEMORY_KEYS}
        self.pool_acquisitions = {}
        self.live_allocations = {}
        self.live_bytes_by_label = {}
        self.live_total_bytes = 0
        self.live_peak = {"total_bytes": 0, "bytes_by_label": {}}
        self.checkpoints = []
        self.steps = []
        self.max_environment = None
        self.status = "created"
        self.error = None
        self.measure_tdvp = False
        self.current_sharded = None
        self._stack = []
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._hook = None

    def start(self, enable_memory=True):
        self.status = "running"
        self._sample("idle")
        if enable_memory:
            self.enable_memory()
        self.flush()
        return self

    def enable_memory(self):
        if self._thread is not None:
            return
        self._install_hook()
        self._thread = threading.Thread(target=self._sampler, daemon=True)
        self._thread.start()

    def stop(self, status="ok", error=None):
        self.status, self.error = status, error
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 3.0 * self.sample_interval))
        self._sample("idle")
        self._remove_hook()
        self.flush()

    def _entry(self, label):
        return self.modules.setdefault(
            label,
            {"calls": 0, "inclusive_seconds": 0.0, "exclusive_seconds": 0.0,
             "samples": 0, "peak": {key: 0.0 for key in self.MEMORY_KEYS}},
        )

    def _sample(self, label=None):
        values = _memory_values()
        with self._lock:
            if label is None:
                label = self._stack[-1]["label"] if self._stack else "idle"
            entry = self._entry(label)
            entry["samples"] += 1
            for key, value in values.items():
                entry["peak"][key] = max(entry["peak"][key], value)
                self.global_peak[key] = max(self.global_peak[key], value)
        return values

    def _sampler(self):
        while not self._stop.wait(self.sample_interval):
            self._sample()

    @contextlib.contextmanager
    def phase(self, label, boundary=True):
        frame = {"label": label, "started": time.perf_counter(), "child": 0.0}
        with self._lock:
            self._entry(label)["calls"] += 1
            self._stack.append(frame)
        if boundary:
            self._sample(label)
        try:
            yield
        finally:
            if boundary:
                self._sample(label)
            elapsed = time.perf_counter() - frame["started"]
            with self._lock:
                popped = self._stack.pop()
                if popped is not frame:
                    raise RuntimeError("unbalanced scaling-profiler phase stack")
                entry = self._entry(label)
                entry["inclusive_seconds"] += elapsed
                entry["exclusive_seconds"] += max(0.0, elapsed - frame["child"])
                if self._stack:
                    self._stack[-1]["child"] += elapsed

    def wrap(self, original, label, tdvp_only=True, after=None):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if tdvp_only and not self.measure_tdvp:
                return original(*args, **kwargs)
            with self.phase(label, boundary=False):
                result = original(*args, **kwargs)
                if after is not None:
                    after(args, kwargs, result)
                return result
        return wrapped

    def checkpoint(self, name, structures=None, extra=None):
        item = {"name": name, "memory": self._sample(), "structures": structures or {}}
        if extra:
            item.update(extra)
        self.checkpoints.append(item)
        self.flush()
        return item

    def _install_hook(self):
        try:
            from cupy.cuda import memory_hook
            profiler = self

            class Hook(memory_hook.MemoryHook):
                name = "MsTTNScalingPoolHook"
                def malloc_postprocess(self, **kwargs):
                    # CuPy's DebugPrintHook documents pmem_id as the pooled
                    # memory object's lifetime identity. Count rounded bytes,
                    # not all-time acquisitions or tensor views.
                    if not kwargs["mem_ptr"]:
                        return
                    key = (kwargs["device_id"], kwargs["pmem_id"])
                    nbytes = int(kwargs["mem_size"])
                    with profiler._lock:
                        label = profiler._stack[-1]["label"] if profiler._stack else "idle"
                        profiler.live_allocations[key] = (label, nbytes)
                        profiler.live_total_bytes += nbytes
                        profiler.live_bytes_by_label[label] = profiler.live_bytes_by_label.get(label, 0) + nbytes
                        if profiler.live_total_bytes > profiler.live_peak["total_bytes"]:
                            profiler.live_peak = {"total_bytes": profiler.live_total_bytes,
                                "bytes_by_label": dict(profiler.live_bytes_by_label)}

                def free_postprocess(self, **kwargs):
                    key = (kwargs["device_id"], kwargs["pmem_id"])
                    with profiler._lock:
                        item = profiler.live_allocations.pop(key, None)
                        if item is not None:
                            label, nbytes = item
                            profiler.live_total_bytes -= nbytes
                            profiler.live_bytes_by_label[label] -= nbytes

                def alloc_postprocess(self, **kwargs):
                    nbytes = int(kwargs["mem_size"])
                    with profiler._lock:
                        label = profiler._stack[-1]["label"] if profiler._stack else "idle"
                        item = profiler.pool_acquisitions.setdefault(
                            label, {"calls": 0, "acquired_bytes": 0, "largest_block_bytes": 0}
                        )
                        item["calls"] += 1
                        item["acquired_bytes"] += nbytes
                        item["largest_block_bytes"] = max(item["largest_block_bytes"], nbytes)

            self._hook = Hook()
            self._hook.__enter__()
        except Exception as exc:
            self.metadata["memory_hook_error"] = repr(exc)

    def _remove_hook(self):
        if self._hook is not None:
            self._hook.__exit__(None, None, None)
            self._hook = None

    def as_dict(self):
        acquisitions = copy.deepcopy(self.pool_acquisitions)
        for item in acquisitions.values():
            item["acquired_gib"] = item["acquired_bytes"] / GIB
            item["largest_block_gib"] = item["largest_block_bytes"] / GIB
        return {
            "metadata": copy.deepcopy(self.metadata),
            "status": self.status,
            "error": copy.deepcopy(self.error),
            "sample_interval_seconds": self.sample_interval,
            "global_peak": copy.deepcopy(self.global_peak),
            "modules": copy.deepcopy(self.modules),
            "pool_acquisitions": acquisitions,
            "tracked_live_pool_peak": copy.deepcopy(self.live_peak),
            "checkpoints": copy.deepcopy(self.checkpoints),
            "steps": copy.deepcopy(self.steps),
            "max_environment": copy.deepcopy(self.max_environment),
            "notes": [
                "No CUDA synchronization is added by timers.",
                "Module peaks overlap and must not be summed.",
                "Raw CuPy-pool acquisitions are attributed to the innermost active phase.",
            ],
        }

    def flush(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
        tmp = self.output_path + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(self.as_dict(), handle, indent=2, sort_keys=True, default=str)
        os.replace(tmp, self.output_path)


def install_ttn_hooks(profiler, driver):
    """Patch the already-imported production modules without changing numerics."""
    from renormalizer.tn import multiset_time_evolution as mte
    from renormalizer.tn.multiset_ttn import MsTTNEnviron, MsTTNS

    restorers = []

    def replace(owner, name, replacement):
        original = getattr(owner, name)
        setattr(owner, name, replacement(original))
        restorers.append((owner, name, original))

    # Initial expansion is outside the timing denominator but its allocations
    # are useful for diagnosing whether a low-GPU run dies before TDVP.
    replace(driver.ms_ttn_shard.ShardedMsTTN, "expand_bond_dimension",
            lambda f: profiler.wrap(f, "setup/bond-expansion", tdvp_only=False))

    original_evolve = driver.ms_ttn_shard.ShardedMsTTN.evolve
    @functools.wraps(original_evolve)
    def evolve(self, *args, **kwargs):
        profiler.current_sharded = self
        if profiler._thread is None:
            profiler.checkpoint("after-setup", structures=driver.memory.snapshot("setup", sharded=self))
            profiler.enable_memory()
        profiler.measure_tdvp = True
        driver.COMM.Barrier()
        from renormalizer.mps.backend import xp
        xp.cuda.get_current_stream().synchronize()
        started = time.perf_counter()
        try:
            with profiler.phase("tdvp/full-step"):
                result = original_evolve(self, *args, **kwargs)
        finally:
            profiler.measure_tdvp = False
        xp.cuda.get_current_stream().synchronize()
        elapsed = time.perf_counter() - started
        import mpi_krylov_patch
        profiler.steps.append({
            "step": len(profiler.steps) + 1, "wall_seconds": elapsed,
            "krylov_stats": copy.deepcopy(vars(mpi_krylov_patch.STATS)),
            "modules": copy.deepcopy(profiler.modules),
        })
        structures = driver.memory.snapshot("step", sharded=self)
        profiler.checkpoint("after-step-%d" % len(profiler.steps), structures=structures)
        return result
    driver.ms_ttn_shard.ShardedMsTTN.evolve = evolve
    restorers.append((driver.ms_ttn_shard.ShardedMsTTN, "evolve", original_evolve))

    # Krylov inclusive time and the matrix action nested inside it.
    original_krylov = mte.expm_krylov
    @functools.wraps(original_krylov)
    def krylov(Afunc, *args, **kwargs):
        @functools.wraps(Afunc)
        def action(vector):
            with profiler.phase("tdvp/hamiltonian-action", boundary=False):
                return Afunc(vector)
        with profiler.phase("tdvp/krylov-solver", boundary=False):
            return original_krylov(action, *args, **kwargs)
    mte.expm_krylov = krylov
    restorers.append((mte, "expm_krylov", original_krylov))

    # Tree decompositions and absorptions.  Exclusive-time accounting prevents
    # nested push/decompose calls from being counted twice.
    for name in ("decompose_to_parent", "decompose_to_child",
                 "push_cano_to_parent", "push_cano_to_child"):
        if hasattr(MsTTNS, name):
            replace(MsTTNS, name, lambda f, label="tdvp/qr-state-update":
                    profiler.wrap(f, label, tdvp_only=True, after=None))
    for name in ("merge_to_parent", "merge_to_child"):
        if hasattr(MsTTNS, name):
            replace(MsTTNS, name, lambda f, label="tdvp/neighbor-tensor-update":
                    profiler.wrap(f, label, tdvp_only=True, after=None))

    original_env_init = MsTTNEnviron.__init__
    @functools.wraps(original_env_init)
    def env_init(self, *args, **kwargs):
        if not profiler.measure_tdvp:
            return original_env_init(self, *args, **kwargs)
        with profiler.phase("tdvp/environment-build"):
            result = original_env_init(self, *args, **kwargs)
        snap = driver.memory.environ_snapshot(self)
        current = profiler.max_environment or {"total_gb": -1.0}
        if snap.get("total_gb", 0.0) > current.get("total_gb", 0.0):
            profiler.max_environment = snap
        profiler.checkpoint("after-environment-build", structures={"environ": snap})
        return result
    MsTTNEnviron.__init__ = env_init
    restorers.append((MsTTNEnviron, "__init__", original_env_init))

    for name in ("build_children_environ_node", "build_parent_environ_node"):
        original = getattr(MsTTNEnviron, name)
        @functools.wraps(original)
        def env_update(self, *args, __original=original, **kwargs):
            inside_initial = any(
                frame["label"] == "tdvp/environment-build" for frame in profiler._stack
            )
            if (not profiler.measure_tdvp) or inside_initial:
                return __original(self, *args, **kwargs)
            with profiler.phase("tdvp/environment-update", boundary=False):
                return __original(self, *args, **kwargs)
        setattr(MsTTNEnviron, name, env_update)
        restorers.append((MsTTNEnviron, name, original))

    replace(driver.ms_ttn_shard.ShardedMsTTN, "normalize",
            lambda f: profiler.wrap(f, "tdvp/normalization", tdvp_only=True))
    return restorers
