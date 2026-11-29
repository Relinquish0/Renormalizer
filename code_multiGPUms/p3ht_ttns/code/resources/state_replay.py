"""Benchmark-only, global-row checkpoints; no checkpoint I/O inside TDVP timers.

Only load trusted checkpoints created by this benchmark (pickle is not safe for
untrusted input). Keeping complete TTNS objects also preserves their gauge,
coefficients, quantum numbers and primitive bases, not just populations.
"""
import gc
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np


def fingerprint(component):
    h = hashlib.sha256()
    h.update(repr(component.coeff).encode())
    for node in component.node_list:
        for value in (node.tensor, node.qn):
            a = np.ascontiguousarray(value)
            h.update(str((a.shape, a.dtype.str)).encode())
            h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def difference(current, reference):
    largest, squared, reference_squared = 0., 0., 0.
    for a, b in zip(current.node_list, reference.node_list):
        if a.tensor.shape != b.tensor.shape:
            raise ValueError('Fresh expansion has different tensor shapes')
        delta = np.asarray(a.tensor) - np.asarray(b.tensor)
        largest = max(largest, float(np.max(np.abs(delta))))
        squared += float(np.vdot(delta.ravel(), delta.ravel()).real)
        reference_squared += float(np.vdot(b.tensor.ravel(), b.tensor.ravel()).real)
    return {'max_abs_tensor_difference': largest,
            'relative_tensor_l2': (squared / max(reference_squared, 1e-300)) ** .5,
            'coeff_abs_difference': float(abs(current.coeff-reference.coeff)),
            'bitwise_identical': fingerprint(current) == fingerprint(reference)}


def install(driver, profiler, output):
    folder = os.environ.get('BENCH_STATE_DIR')
    mode = os.environ.get('BENCH_STATE_MODE', 'off')
    if mode == 'off':
        return
    if mode not in ('save', 'load', 'compare_load') or not folder:
        raise ValueError('Invalid BENCH_STATE_MODE/BENCH_STATE_DIR')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    from renormalizer.tn.multiset_ttn import MsTTNS
    cls = driver.ms_ttn_shard.ShardedMsTTN
    original = cls.expand_bond_dimension
    rank = driver.RANK

    def expand(self, *args, **kwargs):
        if mode in ('save', 'compare_load'):
            original(self, *args, **kwargs)
        rows = list(self.layout.resident)
        report = {'mode': mode, 'state_dir': str(folder), 'rows': {}}
        if mode == 'save':
            if (folder/'manifest.json').exists():
                raise RuntimeError('Refusing to overwrite existing initial-state checkpoint')
            components = self.ms_ttns.to_ttns_list(copy=False)
            for local, global_row in enumerate(rows[:self.n_owned]):
                component = components[local]
                digest = fingerprint(component)
                target = folder/('row%02d.pkl' % global_row)
                with target.open('xb') as stream:
                    pickle.dump(component, stream, protocol=4)
                report['rows'][str(global_row)] = {'sha256': digest}
            gathered = driver.COMM.gather(report['rows'], root=0)
            if rank == 0:
                entries = {k: v for shard in gathered for k, v in shard.items()}
                assert len(entries) == self.nset
                (folder/'manifest.json').write_text(json.dumps({
                    'rows': entries, 'chi': int(os.environ['MAX_BONDDIM']),
                    'topology': os.environ['TREE_X_TOPOLOGY'],
                    'source_job': os.environ.get('SLURM_JOB_ID')}, indent=2))
            driver.COMM.Barrier()
        else:
            manifest = json.loads((folder/'manifest.json').read_text())
            assert manifest['chi'] == int(os.environ['MAX_BONDDIM'])
            assert manifest['topology'] == os.environ['TREE_X_TOPOLOGY']
            fresh = self.ms_ttns.to_ttns_list(copy=False) if mode == 'compare_load' else None
            components = []
            for local, global_row in enumerate(rows):
                with (folder/('row%02d.pkl' % global_row)).open('rb') as stream:
                    component = pickle.load(stream)
                digest = fingerprint(component)
                assert digest == manifest['rows'][str(global_row)]['sha256']
                entry = {'sha256': digest}
                if fresh is not None and local < self.n_owned:
                    entry['fresh_vs_saved'] = difference(fresh[local], component)
                    fresh[local] = None
                report['rows'][str(global_row)] = entry
                components.append(component)
            self.ms_ttns = MsTTNS._from_owned_components(components)
            self.compress_config.set_bonddim(len(self.ms_ttns.bond_dims))
            self.ms_ttns.compress_config = self.compress_config.copy()
            self.ms_ttns.evolve_config = self.evolve_config.copy()
            self._complex_state_ready = False
            del fresh
            gc.collect()
            self._release_setup_memory('after benchmark checkpoint replay')
            self._assert_bond_dims_agree()
        profiler.metadata['initial_state_replay'] = mode
        (output/('rank%d_initial_state.json' % rank)).write_text(json.dumps(report, indent=2))
        driver.logger.info('benchmark initial-state checkpoint %s complete on rank %d', mode, rank)
        return self

    cls.expand_bond_dimension = expand


def record_step_input(sharded, output, rank):
    """Fingerprint actual first-sweep input, after driver normalization."""
    entries = {str(row): fingerprint(component) for row, component in zip(
        sharded.layout.resident, sharded.ms_ttns.to_ttns_list(copy=False))}
    (output/('rank%d_step0_sha256.json' % rank)).write_text(json.dumps(entries, indent=2))
