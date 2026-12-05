"""Matched lattice benchmark with a complete, persistent native TTNS sweep."""
import argparse
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

import renormalizer
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['python', 'upstream', 'native', 'pyttn'])
parser.add_argument('chi', type=int, choices=[64, 256, 512])
parser.add_argument('--steps', type=int, default=20)
parser.add_argument('--observe-every-step', action='store_true')
parser.add_argument('--cache-gib', type=int, default=8)
parser.add_argument('--resident-populations', action='store_true')
parser.add_argument('--no-workspace', action='store_true')
parser.add_argument('--no-layout', action='store_true')
parser.add_argument('--reference-dir', required=True, type=Path)
parser.add_argument('--initial-dir', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
assert socket.gethostname().split('.')[0] == 'weitang-gpu02'
assert len(os.sched_getaffinity(0)) == 1
import cupy as cp
assert cp.cuda.runtime.getDeviceCount() == 1
assert cp.cuda.runtime.getDeviceProperties(0)['name'] == b'Tesla V100-PCIE-32GB'
sys.path.insert(0, str(args.reference_dir))
import benchmark_lattice5 as model
import run as matched
model.CHI = args.chi
initial = args.initial_dir/('initial-singleset-%d.npz' % args.chi)
args.output.parent.mkdir(parents=True, exist_ok=True)
tracefile = args.output.with_suffix('.trace')
assert matched.shared.matched_open(os.fsencode(tracefile)) == 0
report = dict(mode=args.mode, chi=args.chi, device='gpu', steps=args.steps, dt=model.DT,
              node=socket.gethostname(), gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
              cpu=next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                       if s.startswith('model name')),
              cpu_affinity=sorted(os.sched_getaffinity(0)), gpu_bus=cp.cuda.Device(0).pci_bus_id,
              job=os.environ['SLURM_JOB_ID'], observe_every_step=args.observe_every_step,
              resident_populations=args.resident_populations, observation_transfers=[],
              initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
              model_sha256=hashlib.sha256((args.reference_dir/'benchmark_lattice5.py').read_bytes()).hexdigest(),
              driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              native_cache_gib=args.cache_gib,
              matched_policy_sha256=hashlib.sha256((args.reference_dir/'libmatched.so').read_bytes()).hexdigest(),
              source=renormalizer.__file__, status='setup', evolution_seconds=[],
              observation_seconds=[], snapshot_seconds=[], cleanup_seconds=[], population=[],
              explicit_native_transfers=[], executed_native_steps=0, python_numeric_guard=False)
import importlib.metadata
report['versions'] = {name:importlib.metadata.version(name) for name in
                      ['numpy','scipy','opt_einsum']}
report['versions']['cupy'] = cp.__version__
report['python_version'] = sys.version
report['policy_sha256'] = hashlib.sha256(Path(__file__).with_name('policy.py').read_bytes()).hexdigest()
report['reuse_workspace'] = not args.no_workspace
report['strided_gemm'] = not args.no_layout
if args.mode == 'upstream':
    import subprocess
    checkout = Path(renormalizer.__file__).resolve().parents[1]
    report['upstream_commit'] = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    assert report['upstream_commit'] == '3507afde83fd6f408c1c2198aad4dfe455d88312'
    assert not subprocess.check_output(['git','-C',str(checkout),'diff','--name-only'],text=True).strip()
native, current, dirty = None, None, False

def sync():
    cp.cuda.runtime.deviceSynchronize()

def save():
    args.output.write_text(json.dumps(report, indent=2))

try:
    getter = []
    start = perf_counter()
    if args.mode == 'pyttn':
        import pyttn.ttnpp
        binary = Path(pyttn.ttnpp.__file__).resolve()
        assert binary == (args.reference_dir/'src/pyttn/ttnpp.so').resolve()
        report['pyttn_binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
        report['pyttn_source'] = str(binary)
        step, population, _ = model.build_pyttn(False, True, initial, getter.append)
    else:
        from policy import install
        install(matched.shared)
        if args.mode == 'upstream':
            # The frozen builder imports Multiset types unconditionally, although
            # its singleset branch never uses them. Upstream does not export them.
            source = inspect.getsource(model.build_reno).replace('TTNS, TTNO, MsTTNS, MsTTNO','TTNS, TTNO')
            exec(compile(source, str(args.reference_dir/'benchmark_lattice5.py'), 'exec'), model.__dict__)
        step, population, _ = model.build_reno(False, True, initial, getter.append)
    sync()
    report['setup_seconds'] = perf_counter()-start
    with np.load(initial) as frozen:
        matched.inspect_initial('pyttn' if args.mode=='pyttn' else 'renormalizer',
                                False, True, getter[0](), frozen, True)
    if args.mode == 'native':
        from renormalizer._core.ttns import NativeTtns
        from renormalizer._core.engine import require
        variables = inspect.getclosurevars(step).nonlocals
        operator = variables['op']
        observable_operators = inspect.getclosurevars(population).nonlocals['obs']
        current = getter[0]()
        start = perf_counter()
        native = NativeTtns.from_python(current, operator, 0, policy='matched-svd-v1',
                                        cache_bytes=args.cache_gib*1024**3,
                                        reuse_workspace=not args.no_workspace,
                                        strided_gemm=not args.no_layout)
        sync()
        report.update(native_import_seconds=perf_counter()-start,
                      native_instructions=native.instruction_count,
                      planned_instructions=native.planned_instruction_count,
                      svd_count_per_step=native.svd_count,
                      reference_svd_tensor_bytes_per_step=native.reference_svd_tensor_bytes,
                      plan_cache=native.plan_cache_info,
                      binary_sha256=hashlib.sha256(Path(require().__file__).read_bytes()).hexdigest())
        from renormalizer._core import ttns as compiler_module
        report['compiler_sha256'] = hashlib.sha256(Path(compiler_module.__file__).read_bytes()).hexdigest()
        assert native.state.steps == 0 and native.trace.size == 0

        def forbidden(*unused, **kwargs):
            raise RuntimeError('Python TTNS / Lanczos / SVD called during a native sweep')
        from renormalizer.tn import time_evolution
        for name in ['evolve_1site', 'evolve_0site', '_tdvp_ps_forward', '_tdvp_ps_backward', 'expm_krylov']:
            setattr(time_evolution, name, forbidden)
        cp.linalg.svd = forbidden
        report['python_numeric_guard'] = True

        def step():
            global dirty
            native.step(model.DT)
            dirty = True

        def snapshot():
            global current, dirty
            if dirty:
                start = perf_counter()
                current = native.to_python()
                sync()
                report['snapshot_seconds'].append(perf_counter()-start)
                dirty = False
            return current

        def population():
            if args.resident_populations:
                before = native.context.stats
                # The shared singleset model has a single 25-level electronic
                # leaf; locate it by its physical basis, not a hardcoded node ID.
                from renormalizer import BasisMultiElectron
                targets = [(i, j) for i, bn in enumerate(current.basis.node_list)
                           for j, basis in enumerate(bn.basis_sets) if isinstance(basis, BasisMultiElectron)]
                assert len(targets) == 1
                values = native.populations(*targets[0])
                after = native.context.stats
                report['observation_transfers'].append({k:after[k]-before[k] for k in ['h2d_bytes','d2h_bytes']})
                return values
            state = snapshot()
            return [complex(state.expectation(op)).real for op in observable_operators]
        getter = [snapshot]

    start = perf_counter()
    report['population'].append(list(map(float, population())))
    sync()
    report['initial_observation_seconds'] = perf_counter()-start
    report['status'] = 'evolving'
    sync()
    workload_start = perf_counter()
    for i in range(args.steps):
        before = native.context.stats if native is not None else None
        sync()
        start = perf_counter()
        step()
        sync()
        cleanup_start = perf_counter()
        gc.collect()
        report['cleanup_seconds'].append(perf_counter()-cleanup_start)
        report['evolution_seconds'].append(perf_counter()-start)
        if native is not None:
            report['executed_native_steps'] += 1
            after = native.context.stats
            report['explicit_native_transfers'].append({key:after[key]-before[key]
                                                       for key in ['h2d_bytes', 'd2h_bytes',
                                                                   'system_allocations', 'system_frees',
                                                                   'pack_calls','pack_bytes','transpose_gemms']})
        if args.observe_every_step or i+1 == args.steps:
            start = perf_counter()
            p = np.asarray(population())
            sync()
            report['observation_seconds'].append(perf_counter()-start)
            assert np.isfinite(p).all() and abs(p.sum()-1) < 1e-7 and p.min() > -1e-9
            report['population'].append(p.tolist())
        save()
        print(args.mode, args.chi, i+1, report['evolution_seconds'][-1], flush=True)
    sync()
    report['workload_seconds'] = perf_counter()-workload_start
    assert matched.shared.matched_close() == 0
    if native is not None:
        native.trace.tofile(tracefile)
        assert native.state.steps == args.steps
        report['context_stats'] = native.context.stats
    with np.load(initial) as frozen:
        report.update(matched.trace_check(tracefile, frozen, 1, args.steps))
        matched.inspect_initial('pyttn' if args.mode=='pyttn' else 'renormalizer',
                                False, True, getter[0](), frozen, False)
    if args.mode != 'pyttn':
        state = getter[0]()
        np.savez(args.output.with_suffix('.final.npz'), coeff=state.coeff,
                 **{'node_%d' % i: n.tensor for i, n in enumerate(state.node_list)})
    else:
        # Neutral TTNS interchange for whole-state validation, outside timing.
        # pyTTN omits the dimension-one physical axis of internal dummy nodes.
        from pyttn.linalg import Matrix
        state = getter[0]()
        with np.load(initial) as frozen:
            internal = set(frozen['parents'].tolist())
        tensors = {}
        for i in range(state.ntensors()):
            node = state[i]
            data = np.array(Matrix(node.as_matrix(), backend='blas'), copy=True)
            data = data.reshape(tuple(node.dims())+(node.hrank(False),))
            if i in internal:
                data = np.expand_dims(data, -2)
            tensors['node_%d' % i] = data
        np.savez(args.output.with_suffix('.final.npz'), coeff=1.0, **tensors)
    report.update(status='completed', total_evolution_seconds=sum(report['evolution_seconds']),
                  total_observation_seconds=sum(report['observation_seconds']))
    save()
except Exception as exc:
    report.update(status='failed', error=repr(exc))
    save()
    raise
