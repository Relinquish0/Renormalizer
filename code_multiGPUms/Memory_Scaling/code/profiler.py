"""Module sampling, raw pool acquisition accounting and deferred CUDA events.

No synchronization, MPI operation or disk write is added to a solver loop.
Module peaks overlap. Raw acquisition attribution is not a live tensor snapshot.
"""
from collections import defaultdict
from contextlib import contextmanager
import functools
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from renormalizer.mps.backend import USE_GPU, xp
import memory

GIB = 2**30


def cgroup_memory():
    """Resolve the actual Slurm cgroup; support cgroup v2 and v1."""
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _, controllers, rel = line.split(':', 2)
        if not controllers:
            base = Path('/sys/fs/cgroup') / rel.lstrip('/')
            names = ['memory.current', 'memory.peak', 'memory.max', 'memory.events']
        elif 'memory' in controllers.split(','):
            base = Path('/sys/fs/cgroup/memory') / rel.lstrip('/')
            names = ['memory.usage_in_bytes', 'memory.max_usage_in_bytes',
                     'memory.limit_in_bytes', 'memory.failcnt']
        else:
            continue
        result = {'path': str(base)}
        for name in names:
            path = base / name
            if path.exists():
                result[name] = path.read_text().strip()
        return result
    return {}


class Profiler:
    def __init__(self, out, rank):
        self.out, self.rank = Path(out), rank
        self.stack = ['imports']
        self.peak = defaultdict(float)
        self.modules = defaultdict(lambda: defaultdict(float))
        self.wall = defaultdict(float)
        self.exclusive = defaultdict(float)
        self.frames = []
        self.calls = defaultdict(int)
        self.acquisitions = defaultdict(int)
        self.cuda_seconds = defaultdict(float)
        self.pending = []
        self.checkpoints = []
        self.steps = []
        self.halt = threading.Event()
        self.start_time = time.perf_counter()
        self.errors = []
        self.hook_calls = 0

    def sample(self):
        used, total, device, capacity = memory.gpu_report() if USE_GPU else (0, 0, 0, 0)
        values = dict(host_rss_gib=memory.host_rss_gb(),
                      host_hwm_gib=memory.host_peak_gb(),
                      gpu_pool_used_gib=used, gpu_pool_total_gib=total,
                      gpu_device_used_gib=device, gpu_device_total_gib=capacity)
        label = self.stack[-1]
        for key, value in values.items():
            self.peak[key] = max(self.peak[key], value)
            self.modules[label][key] = max(self.modules[label][key], value)
        return values

    def start(self):
        if USE_GPU:
            # CuPy exposes readiness as Event.done (a property), not query().
            # Check before paying for model construction or initial expansion.
            if not hasattr(xp.cuda.Event, 'done'):
                raise RuntimeError('CUDA profiling requires cupy.cuda.Event.done')
            from cupy.cuda.memory_hook import MemoryHook
            owner = self

            class AllocationHook(MemoryHook):
                name = 'HolsteinScalingAcquisitions'

                def alloc_postprocess(self, device_id, mem_size, mem_ptr):
                    if mem_ptr:
                        owner.hook_calls += 1
                        owner.acquisitions[owner.stack[-1]] += int(mem_size)

            self.hook = AllocationHook()
            # Hooks are thread local; install on the computation thread.
            self.hook.__enter__()
        self.sample()
        def poll():
            try:
                if USE_GPU:
                    xp.cuda.Device(0).use()
                while not self.halt.wait(float(os.getenv('MEM_SAMPLE_INTERVAL', '0.1'))):
                    self.sample()
            except Exception as exc:
                self.errors.append(repr(exc))
        self.thread = threading.Thread(target=poll, daemon=True)
        self.thread.start()

    @contextmanager
    def phase(self, label):
        self.stack.append(label)
        begin = time.perf_counter()
        frame = [0.0]
        self.frames.append(frame)
        try:
            yield
        finally:
            elapsed = time.perf_counter() - begin
            self.wall[label] += elapsed
            self.exclusive[label] += elapsed - frame[0]
            self.frames.pop()
            if self.frames:
                self.frames[-1][0] += elapsed
            self.calls[label] += 1
            self.stack.pop()

    @contextmanager
    def event(self, label):
        if not USE_GPU:
            yield
            return
        begin, end = xp.cuda.Event(), xp.cuda.Event()
        begin.record()
        try:
            yield
        finally:
            end.record()
            self.pending.append((label, begin, end))

    def drain_events(self):
        """Query only; called after existing blocking scalar reductions / step end."""
        waiting = []
        for label, begin, end in self.pending:
            if end.done:
                self.cuda_seconds[label] += xp.cuda.get_elapsed_time(begin, end) / 1000
            else:
                waiting.append((label, begin, end))
        self.pending = waiting

    def wrap(self, obj, name, label, event=False, drain=False):
        original = getattr(obj, name)
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            with self.phase(label):
                if event:
                    with self.event(label):
                        result = original(*args, **kwargs)
                else:
                    result = original(*args, **kwargs)
            if drain:
                self.drain_events()
            return result
        setattr(obj, name, wrapped)

    def checkpoint(self, label, job=None):
        record = dict(label=label, elapsed_s=time.perf_counter()-self.start_time,
                      memory=self.sample())
        if job is not None:
            from mpi_common import AlphaLayout
            from structures import structure_breakdown
            record['structures'] = structure_breakdown(job)
            record['state'] = memory.snapshot(label, job.latest_mps, job.ms_model,
                                   AlphaLayout(job.ms_model.N_electron).owned)
        if self.rank == 0:
            record['cgroup'] = cgroup_memory()
        self.checkpoints.append(record)
        with (self.out / f'rank{self.rank}_memory.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')

    def stop(self):
        self.halt.set()
        self.thread.join()
        self.sample()
        self.drain_events()
        if USE_GPU:
            self.hook.__exit__(None, None, None)
            if not self.hook_calls:
                self.errors.append('CuPy raw allocation hook recorded no acquisitions')
        result = dict(global_peak=dict(self.peak), modules=dict(self.modules),
            pool_acquisitions_bytes=dict(self.acquisitions), wall_seconds=dict(self.wall),
            exclusive_wall_seconds=dict(self.exclusive),
            calls=dict(self.calls), cuda_seconds=dict(self.cuda_seconds),
            pending_events=len(self.pending), checkpoints=self.checkpoints,
            steps=self.steps, errors=self.errors)
        (self.out/f'rank{self.rank}_profile.json').write_text(json.dumps(result, indent=2))
        return result


def install_hooks(p):
    from renormalizer.multiset.multiset_model import MultisetModel
    from renormalizer.multiset.multiset_mps import MultisetMps
    from renormalizer.mps.lib import Environ
    import mpi_shard_patch as shard
    import mpi_krylov_patch as krylov
    for obj, name, label in [
        (MultisetModel, '__init__', 'setup/multiset-model'),
        (MultisetModel, '_get_or_build_environ_list', 'tdvp/environment-cache'),
        (MultisetModel, '_build_environ_list', 'tdvp/environment-build'),
        (Environ, 'GetLR', 'tdvp/environment-update'),
        (MultisetModel, '_build_site_batched_data', 'tdvp/site-groups'),
        (MultisetModel, '_build_reverse_batched_data', 'tdvp/reverse-groups'),
        (MultisetModel, '_batched_qr_qn', 'tdvp/qr'),
        (MultisetModel, '_compute_multiset_norm', 'tdvp/norm'),
        (MultisetModel, '_rescale_environ_cache_after_normalize', 'tdvp/rescale'),
        (MultisetMps, 'ms_normalize', 'tdvp/normalize'),
        (shard, '_sync_ghost_site', 'tdvp/neighbor'),
        (shard, '_set_ghost_qn', 'tdvp/neighbor-qn'),
        (shard, '_prepare_tdvp_state', 'tdvp/state-preparation'),
        (krylov, 'expm_krylov_distributed', 'tdvp/krylov-solver'),
    ]:
        p.wrap(obj, name, label)
    # Timed CUDA-event Afunc interval; includes gaps caused by host MPI staging.
    p.wrap(MultisetModel, '_apply_hop_batched', 'tdvp/hv', event=True)
    p.wrap(krylov, '_distributed_vdot_real', 'krylov/projection', event=True, drain=True)
    p.wrap(krylov, '_distributed_norm', 'krylov/residual-norm', event=True, drain=True)
    p.wrap(krylov, '_expm_krylov_local', 'krylov/reconstruction', event=True)
    # Allocation tags for basis construction/growth are explicit in the frozen solver.
    krylov._PROFILE = p
    shard._PROFILE = p
