"""Run the archived 5x5 singleset protocol with the existing native graph core."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from time import perf_counter

import renormalizer
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', choices=['python', 'native', 'pyttn'])
parser.add_argument('device', choices=['cpu', 'gpu'])
parser.add_argument('chi', type=int, choices=[64, 256, 512])
parser.add_argument('--steps', type=int, default=20)
parser.add_argument('--verify-local', action='store_true')
parser.add_argument('--observations', choices=['every-step', 'final-only'],
                    default=os.environ.get('LATTICE5_OBSERVATIONS', 'every-step'))
parser.add_argument('--collect-after-step', action='store_true',
                    default=os.environ.get('LATTICE5_COLLECT', '0') == '1')
parser.add_argument('--reference-dir', type=Path, required=True)
parser.add_argument('--initial-dir', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
assert socket.gethostname().split('.')[0] == 'weitang-gpu02'
assert len(os.sched_getaffinity(0)) == 1
sys.path.insert(0, str(args.reference_dir))
import benchmark_lattice5 as model
import run as matched

model.CHI = args.chi
gpu = args.device == 'gpu'
sync = lambda: None
if gpu:
    import cupy as cp
    assert cp.cuda.runtime.getDeviceCount() == 1
    assert cp.cuda.runtime.getDeviceProperties(0)['name'] == b'Tesla V100-PCIE-32GB'
    sync = cp.cuda.runtime.deviceSynchronize
initial = args.initial_dir / ('initial-singleset-%d.npz' % args.chi)
args.output.parent.mkdir(parents=True, exist_ok=True)
trace = args.output.with_suffix('.trace')
assert matched.shared.matched_open(os.fsencode(trace)) == 0
stats, context = {}, None
if args.mode == 'pyttn':
    build = model.build_pyttn
else:
    matched.install()
    build = model.build_reno
    if args.mode == 'native':
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import adapter
        stats, context = adapter.install(gpu, args.verify_local)

report = dict(mode=args.mode, device=args.device, chi=args.chi, steps=args.steps,
              observation_schedule=args.observations,
              collect_after_step=args.collect_after_step, collection_records=[],
              dt=model.DT, node=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'),
              initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
              source_scripts_sha256={name: hashlib.sha256((args.reference_dir/name).read_bytes()).hexdigest()
                                     for name in ['benchmark_lattice5.py', 'renormalizer_adapter.py', 'libmatched.so']},
              harness_source_sha256={name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                     for name in ['run.py', 'adapter.py', 'bench.sh']},
              evolution_seconds=[], observation_seconds=[], population=[], status='setup',
              cpu=next(s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                       if s.startswith('model name')),
              gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode() if gpu else None,
              execution_boundary='C++ effective-Hamiltonian contractions; Python matched Lanczos, SVD and TTNS sweep'
              if args.mode == 'native' else args.mode)

def save():
    report['native_stats'] = stats
    args.output.write_text(json.dumps(report, indent=2))

try:
    getter = []
    start = perf_counter()
    step, population, _ = build(False, gpu, initial, getter.append)
    sync()
    report['setup_seconds'] = perf_counter()-start
    with np.load(initial) as frozen:
        matched.inspect_initial('pyttn' if args.mode == 'pyttn' else 'renormalizer',
                                False, gpu, getter[0](), frozen, True)
    report['status'] = 'evolving'
    for i in range(args.steps+1):
        if i:
            sync()
            start = perf_counter()
            step()
            sync()
            if args.collect_after_step:
                def rss_kib():
                    return int(next(s.split()[1] for s in Path('/proc/self/status').read_text().splitlines()
                                    if s.startswith('VmRSS:')))
                before = rss_kib()
                cleanup_start = perf_counter()
                unreachable = gc.collect()
                report['collection_records'].append(dict(before_rss_kib=before, after_rss_kib=rss_kib(),
                                                          unreachable=unreachable,
                                                          seconds=perf_counter()-cleanup_start))
            report['evolution_seconds'].append(perf_counter()-start)
        if args.observations == 'every-step' or i == args.steps:
            start = perf_counter()
            value = np.asarray(population())
            sync()
            report['observation_seconds'].append(perf_counter()-start)
            assert np.isfinite(value).all() and abs(value.sum()-1) < 1e-7 and value.min() > -1e-9
            report['population'].append(value.tolist())
        save()
        print(args.mode, args.device, args.chi, i, flush=True)
    assert matched.shared.matched_close() == 0
    with np.load(initial) as frozen:
        report.update(matched.trace_check(trace, frozen, 1, args.steps))
        matched.inspect_initial('pyttn' if args.mode == 'pyttn' else 'renormalizer',
                                False, gpu, getter[0](), frozen, False)
    if args.mode != 'pyttn':
        state = getter[0]()
        np.savez(args.output.with_suffix('.final.npz'),
                 coeff=state.coeff, **{'node_%d' % i: n.tensor for i, n in enumerate(state.node_list)})
    report['total_evolution_seconds'] = sum(report['evolution_seconds'])
    report['total_observation_seconds'] = sum(report['observation_seconds'][1:])
    if context is not None:
        report['context_stats'] = context.stats
        assert stats['applications'] > 0
    report['status'] = 'completed'
    save()
except Exception as exc:
    report.update(status='failed', error=repr(exc))
    save()
    raise
