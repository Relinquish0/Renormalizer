"""Actual process/GPU samples and independent tensor byte accounting."""
import json
from pathlib import Path
import threading
import time
import numpy as np
import mpi_common as common
from renormalizer.mps.backend import USE_GPU, xp

GIB = 2**30


def sample():
    used, reserved, device, capacity = common.gpu_report()
    return dict(host_rss_gib=common.host_rss_gb(), host_hwm_gib=common.host_peak_gb(),
                gpu_pool_used_gib=used, gpu_pool_reserved_gib=reserved,
                gpu_device_used_gib=device, gpu_device_capacity_gib=capacity)


def array_bytes(values):
    seen = set()
    def count(x):
        if isinstance(x, (tuple, list)):
            return sum(count(y) for y in x)
        if isinstance(x, dict):
            return sum(count(y) for y in x.values())
        if not hasattr(x, 'nbytes'):
            return 0
        # Environment entries are views: count the backing buffer once.
        while getattr(x, 'base', None) is not None and hasattr(x.base, 'nbytes'):
            x = x.base
        if id(x) in seen:
            return 0
        seen.add(id(x))
        return x.nbytes
    return count(values)


def structures(shard, env=None):
    state = sum(n.tensor.nbytes for n in shard.state.node_list)
    owned = state * shard.layout.n_owned // shard.layout.n_resident
    operator = array_bytes(shard.operator.pair_node_tensors)
    data = dict(state_resident_host_bytes=state, state_owned_host_bytes=owned,
                operator_host_bytes=operator,
                device_operator_cache_bytes=shard.operator.node_groups.device_bytes(),
                device_operator_cache_nodes=len(shard.operator.node_groups.cache),
                owned=shard.layout.n_owned, ghost=shard.layout.n_ghost,
                resident=shard.layout.n_resident, active_pairs=len(shard.global_pairs))
    if env is not None:
        data['environment_host_bytes'] = array_bytes([env.children_envs, env.parent_envs])
    return data


class Probe:
    def __init__(self, out):
        self.out = Path(out)
        self.peak = {}
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def observe(self):
        values = sample()
        with self.lock:
            for k, v in values.items():
                self.peak[k] = max(self.peak.get(k, 0), v)
        return values

    def run(self):
        if USE_GPU:
            xp.cuda.Device(0).use()
        while not self.halt.is_set():
            self.observe()
            self.halt.wait(.2)

    def record(self, label, shard=None, env=None):
        current = self.observe()
        with self.lock:
            peak = dict(self.peak)
        record = dict(timestamp=time.time(), rank=common.RANK, label=label,
                      current=current, sampled_peak=peak)
        if shard is not None:
            record['structures'] = structures(shard, env)
        with (self.out / ('rank%d_memory.jsonl' % common.RANK)).open('a') as f:
            f.write(json.dumps(record) + '\n')
        return record

    def close(self):
        self.halt.set()
        self.thread.join(timeout=5)
