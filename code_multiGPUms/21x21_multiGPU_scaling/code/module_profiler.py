# -*- coding: utf-8 -*-

"""Low-overhead module-level host/GPU memory profiling.

The profiler combines two complementary measurements:

* a background sampler records process RSS and CuPy/device high-water marks
  while a labelled calculation module is active;
* ``structure_breakdown`` walks the arrays retained by the multiset state,
  environment cache, active MPOs and site-batching templates.

Module peaks overlap and therefore must not be added.  The structure totals are
additive (within a snapshot) because arrays are de-duplicated by object id.
"""

import contextlib
import copy
import functools
import json
import os
import resource
import threading
import time


GIB = 1024.0**3


def _host_rss_gib():
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / (1024.0**2)
    except OSError:
        pass
    return 0.0


def _host_maxrss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**2)


def _gpu_values():
    try:
        import cupy

        # CUDA's current device is thread-local.  The MPI driver selects a GPU
        # in its main thread, so the background sampler must explicitly select
        # the same ordinal instead of silently querying device 0 on every rank.
        gpu_id = int(os.environ.get("RENO_GPU", "0"))
        with cupy.cuda.Device(gpu_id):
            pool = cupy.get_default_memory_pool()
            free, total = cupy.cuda.runtime.memGetInfo()
            pool_used = pool.used_bytes()
            pool_total = pool.total_bytes()
        return {
            "gpu_pool_used_gib": pool_used / GIB,
            "gpu_pool_total_gib": pool_total / GIB,
            "gpu_device_used_gib": (total - free) / GIB,
            "gpu_device_total_gib": total / GIB,
        }
    except Exception:
        return {
            "gpu_pool_used_gib": 0.0,
            "gpu_pool_total_gib": 0.0,
            "gpu_device_used_gib": 0.0,
            "gpu_device_total_gib": 0.0,
        }


def memory_values():
    values = {
        "host_rss_gib": _host_rss_gib(),
        "host_maxrss_gib": _host_maxrss_gib(),
    }
    values.update(_gpu_values())
    return values


class ModuleProfiler:
    """Attribute sampled high-water marks to the innermost active module."""

    MEMORY_KEYS = (
        "host_rss_gib",
        "host_maxrss_gib",
        "gpu_pool_used_gib",
        "gpu_pool_total_gib",
        "gpu_device_used_gib",
        "gpu_device_total_gib",
    )

    def __init__(self, output_path, sample_interval=0.1, metadata=None):
        self.output_path = output_path
        self.sample_interval = float(sample_interval)
        self.metadata = dict(metadata or {})
        self.metadata.setdefault("pid", os.getpid())
        self.metadata.setdefault("slurm_job_id", os.environ.get("SLURM_JOB_ID"))
        self.metadata.setdefault("hostname", os.uname().nodename)
        self._lock = threading.RLock()
        self._stack = []
        self._stats = {}
        self._checkpoints = []
        self._global_peak = {key: 0.0 for key in self.MEMORY_KEYS}
        self._pool_acquisitions = {}
        self._allocation_hook = None
        self._pool_initial_total_gib = 0.0
        self._stop = threading.Event()
        self._thread = None
        self.status = "created"
        self.error = None

    def start(self):
        self.status = "running"
        initial = self._record_sample("idle")
        self._pool_initial_total_gib = initial["gpu_pool_total_gib"]
        self._install_allocation_hook()
        self._thread = threading.Thread(target=self._sampler, daemon=True)
        self._thread.start()
        self.flush()
        return self

    def stop(self, status="ok", error=None):
        self.status = status
        self.error = error
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 3 * self.sample_interval))
        self._record_sample("idle")
        self._remove_allocation_hook()
        self.flush()

    def _install_allocation_hook(self):
        """Attribute new raw CuPy-pool blocks to the innermost active phase.

        Unlike interval sampling, CuPy's raw-allocation callback cannot miss a
        brief allocation.  The acquired-byte totals are additive because the
        default pool retains the raw blocks for reuse.
        """
        try:
            from cupy.cuda import memory_hook

            profiler = self

            class PoolAcquisitionHook(memory_hook.MemoryHook):
                name = "RenoPoolAcquisitionHook"

                def alloc_postprocess(self, **kwargs):
                    profiler._record_pool_acquisition(
                        int(kwargs["device_id"]), int(kwargs["mem_size"])
                    )

            self._allocation_hook = PoolAcquisitionHook()
            self._allocation_hook.__enter__()
        except Exception as exc:
            self.metadata["pool_allocation_hook_error"] = repr(exc)
            self._allocation_hook = None

    def _remove_allocation_hook(self):
        if self._allocation_hook is None:
            return
        try:
            self._allocation_hook.__exit__(None, None, None)
        finally:
            self._allocation_hook = None

    def _record_pool_acquisition(self, device_id, nbytes):
        with self._lock:
            label = self._stack[-1] if self._stack else "idle"
            entry = self._pool_acquisitions.setdefault(
                label,
                {"calls": 0, "acquired_bytes": 0, "largest_block_bytes": 0, "by_device_bytes": {}},
            )
            entry["calls"] += 1
            entry["acquired_bytes"] += nbytes
            entry["largest_block_bytes"] = max(entry["largest_block_bytes"], nbytes)
            key = str(device_id)
            entry["by_device_bytes"][key] = entry["by_device_bytes"].get(key, 0) + nbytes

    def _pool_acquisition_snapshot(self):
        with self._lock:
            result = copy.deepcopy(self._pool_acquisitions)
        for entry in result.values():
            entry["acquired_gib"] = entry["acquired_bytes"] / GIB
            entry["largest_block_gib"] = entry["largest_block_bytes"] / GIB
            entry["by_device_gib"] = {
                key: value / GIB for key, value in entry["by_device_bytes"].items()
            }
        return result

    def _sampler(self):
        while not self._stop.wait(self.sample_interval):
            with self._lock:
                label = self._stack[-1] if self._stack else "idle"
            self._record_sample(label)

    def _entry(self, label):
        return self._stats.setdefault(
            label,
            {
                "calls": 0,
                "inclusive_seconds": 0.0,
                "samples": 0,
                "peak": {key: 0.0 for key in self.MEMORY_KEYS},
            },
        )

    def _record_sample(self, label=None):
        values = memory_values()
        with self._lock:
            if label is None:
                label = self._stack[-1] if self._stack else "idle"
            entry = self._entry(label)
            entry["samples"] += 1
            for key, value in values.items():
                entry["peak"][key] = max(entry["peak"][key], value)
                self._global_peak[key] = max(self._global_peak[key], value)
        return values

    @contextlib.contextmanager
    def phase(self, label, boundary_sample=True):
        started = time.perf_counter()
        with self._lock:
            self._stack.append(label)
            self._entry(label)["calls"] += 1
        if boundary_sample:
            self._record_sample(label)
        try:
            yield
        finally:
            if boundary_sample:
                self._record_sample(label)
            elapsed = time.perf_counter() - started
            with self._lock:
                self._entry(label)["inclusive_seconds"] += elapsed
                if not self._stack or self._stack[-1] != label:
                    raise RuntimeError("memory profiler phase stack is unbalanced")
                self._stack.pop()

    def wrap(self, callable_, label, boundary_sample=True, after=None):
        @functools.wraps(callable_)
        def wrapped(*args, **kwargs):
            with self.phase(label, boundary_sample=boundary_sample):
                result = callable_(*args, **kwargs)
                if after is not None:
                    after(args, kwargs, result)
                return result

        wrapped._reno_memory_profile_original = callable_
        return wrapped

    def checkpoint(self, name, structures=None, extra=None):
        record = {
            "name": name,
            "timestamp_unix": time.time(),
            "memory": self._record_sample(),
            "pool_acquisitions_cumulative": self._pool_acquisition_snapshot(),
        }
        if structures is not None:
            record["structures"] = structures
        if extra:
            record.update(extra)
        with self._lock:
            self._checkpoints.append(record)
        self.flush()
        return record

    def as_dict(self):
        with self._lock:
            return copy.deepcopy({
                "metadata": self.metadata,
                "status": self.status,
                "error": self.error,
                "sample_interval_seconds": self.sample_interval,
                "global_peak": self._global_peak,
                "modules": self._stats,
                "pool_initial_total_gib": self._pool_initial_total_gib,
                "pool_acquisitions": self._pool_acquisition_snapshot(),
                "checkpoints": self._checkpoints,
                "notes": [
                    "Module peaks overlap and are not additive.",
                    "CuPy pool total is a retained high-water mark and is more reliable than interval sampling for short allocations.",
                    "pool_acquisitions attributes every new raw CuPy-pool block to the innermost active module; acquired-byte totals are additive while the default pool retains blocks.",
                    "Structure totals de-duplicate arrays by object identity within each snapshot.",
                ],
            })

    def flush(self):
        directory = os.path.dirname(os.path.abspath(self.output_path))
        os.makedirs(directory, exist_ok=True)
        tmp = self.output_path + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(self.as_dict(), handle, indent=2, sort_keys=True)
        os.replace(tmp, self.output_path)


def _underlying(value):
    return getattr(value, "array", value)


def _add_array(category, value, seen):
    value = _underlying(value)
    nbytes = int(getattr(value, "nbytes", 0))
    if nbytes <= 0 or id(value) in seen:
        return
    seen.add(id(value))
    location = "device" if type(value).__module__.split(".")[0] == "cupy" else "host"
    category[location + "_bytes"] += nbytes
    category["n_arrays"] += 1


def _category():
    return {"host_bytes": 0, "device_bytes": 0, "n_arrays": 0}


def _finish_category(category):
    return {
        "host_gib": category["host_bytes"] / GIB,
        "device_gib": category["device_bytes"] / GIB,
        "total_gib": (category["host_bytes"] + category["device_bytes"]) / GIB,
        "n_arrays": category["n_arrays"],
    }


def structure_breakdown(ms_mps=None, ms_model=None, owned_alphas=None):
    """Return additive sizes of major retained multiset array structures."""
    seen = set()
    result = {}

    if ms_model is not None:
        mpo = _category()
        for active_mpo in getattr(ms_model, "_active_pair_mpos", ()):
            if active_mpo is None:
                continue
            for tensor in active_mpo:
                _add_array(mpo, tensor, seen)
        result["active_mpo"] = _finish_category(mpo)

        templates = _category()
        for site_templates in getattr(ms_model, "_site_group_templates", ()):
            for template in site_templates:
                for key in ("W", "S", "alpha_idx", "beta_idx"):
                    if key in template:
                        _add_array(templates, template[key], seen)
        result["batching_templates"] = _finish_category(templates)

    if ms_mps is not None:
        resident = _category()
        owned = _category()
        per_set_gib = []
        resident_seen = set()
        for alpha, mps in enumerate(ms_mps.msmps):
            if mps is None:
                continue
            set_bytes = 0
            for tensor in mps:
                array = _underlying(tensor)
                nbytes = int(getattr(array, "nbytes", 0))
                if id(array) not in resident_seen:
                    resident_seen.add(id(array))
                    set_bytes += nbytes
                _add_array(resident, tensor, seen)
            per_set_gib.append(set_bytes / GIB)
            if owned_alphas is None or alpha in owned_alphas:
                for tensor in mps:
                    # ``owned`` is an informational total; use a separate seen
                    # set so it is not suppressed by the resident category.
                    array = _underlying(tensor)
                    nbytes = int(getattr(array, "nbytes", 0))
                    if nbytes > 0:
                        location = (
                            "device"
                            if type(array).__module__.split(".")[0] == "cupy"
                            else "host"
                        )
                        owned[location + "_bytes"] += nbytes
                        owned["n_arrays"] += 1
        result["mps_resident"] = _finish_category(resident)
        result["mps_resident"].update(
            n_sets=len(per_set_gib),
            per_set_mean_gib=(sum(per_set_gib) / len(per_set_gib) if per_set_gib else 0.0),
            per_set_max_gib=(max(per_set_gib) if per_set_gib else 0.0),
        )
        result["mps_owned"] = _finish_category(owned)

    if ms_model is not None:
        environments = _category()
        cache = getattr(ms_model, "_environ_cache", None)
        n_environ = 0
        if cache:
            for environ in cache.get("envs", ()):
                if environ is None:
                    continue
                n_environ += 1
                for array in environ._virtual_disk.values():
                    _add_array(environments, array, seen)
        result["environments"] = _finish_category(environments)
        result["environments"]["n_environ"] = n_environ

    result["known_arrays_total"] = {
        "host_gib": sum(v.get("host_gib", 0.0) for k, v in result.items() if k != "mps_owned"),
        "device_gib": sum(v.get("device_gib", 0.0) for k, v in result.items() if k != "mps_owned"),
    }
    result["known_arrays_total"]["total_gib"] = (
        result["known_arrays_total"]["host_gib"]
        + result["known_arrays_total"]["device_gib"]
    )
    return result


def install_hooks(profiler):
    """Install calculation-module wrappers after any MPI patches are active."""
    import renormalizer.multiset.multiset_model as mm
    import renormalizer.multiset.multiset_mps as ms_mps_module
    import renormalizer.multiset.multiset_mpo as ms_mpo_module
    import renormalizer.multiset.multiset_tdjob as tdjob

    def replace(cls, name, label, boundary_sample=True, after=None):
        original = getattr(cls, name)
        setattr(
            cls,
            name,
            profiler.wrap(
                original,
                label,
                boundary_sample=boundary_sample,
                after=after,
            ),
        )

    def after_msmodel(args, kwargs, result):
        self = args[0]
        profiler.checkpoint(
            "after-multiset-model-mpo",
            structures=structure_breakdown(ms_model=self),
        )

    def after_init_mps(args, kwargs, result):
        self = args[0]
        profiler.checkpoint(
            "after-initial-mps-expand",
            structures=structure_breakdown(ms_mps=result, ms_model=self.ms_model),
        )

    def after_environ(args, kwargs, result):
        self, state = args[0], args[1]
        owned = None
        try:
            import mpi_common

            owned = set(mpi_common.AlphaLayout(len(state.msmps)).owned)
        except Exception:
            pass
        profiler.checkpoint(
            "after-environment-build",
            structures=structure_breakdown(state, self, owned),
        )

    replace(mm.MultisetModel, "__init__", "setup/multiset-model-mpo", after=after_msmodel)
    replace(mm.MultisetModel, "SplitHamTerm", "setup/hamiltonian-split")
    replace(mm.MultisetModel, "ConstructInitModel", "setup/initial-vibrational-model")
    replace(mm.MultisetModel, "ConstructMsModel", "setup/multiset-model-matrix")
    replace(ms_mpo_module.MultisetMpo, "_ConstructMsMpo", "setup/multiset-mpo")
    replace(mm.MultisetModel, "_active_mpo_select_grouping", "setup/batching-templates")
    replace(
        tdjob.MultisetChargeDiffusionDynamics,
        "init_mps",
        "setup/initial-mps-expand",
        after=after_init_mps,
    )
    replace(ms_mps_module.MultisetMps, "to_complex", "tdvp/state-to-complex")
    replace(mm.MultisetModel, "expand_bond_dimension_multiset", "setup/bond-expansion")
    replace(mm.MultisetModel, "Hamiltonian", "setup/initial-energy")
    # The expensive retained-structure walk belongs to a real cache build,
    # not to every lightweight cache lookup.  This keeps repeated TDVP steps
    # on their normal fast path while still capturing the allocated cache.
    replace(
        mm.MultisetModel,
        "_build_environ_list",
        "tdvp/environment-build",
        after=after_environ,
    )
    replace(
        mm.MultisetModel,
        "_get_or_build_environ_list",
        "tdvp/environment-cache-access",
    )
    replace(mm.MultisetModel, "_build_site_batched_data", "tdvp/batched-data")
    replace(mm.MultisetModel, "_build_reverse_batched_data", "tdvp/batched-data")
    replace(mm.MultisetModel, "_batched_qr_qn", "tdvp/qr-state-update", boundary_sample=False)
    replace(mm.MultisetModel, "_apply_hop_batched", "tdvp/hamiltonian-action", boundary_sample=False)
    replace(mm.MultisetModel, "_compute_multiset_norm", "tdvp/normalization-observables")
    replace(tdjob.MultisetChargeDiffusionDynamics, "process_mps", "observables")

    # MultisetModel imports this function into its own module namespace, and the
    # MPI patch replaces that alias.  Wrapping the alias here covers both paths.
    mm.expm_krylov = profiler.wrap(mm.expm_krylov, "tdvp/krylov-solver")
