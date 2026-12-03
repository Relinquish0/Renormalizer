"""CPU baseline; run in a Slurm allocation with BLAS thread counts set externally.

No algorithm patches. JSON includes every sample; profiles are separate from timing.
"""
import argparse
import contextlib
import cProfile
import io
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import resource
import shutil
import statistics
import subprocess
import time

import renormalizer
import numpy as np
import scipy
from scipy.linalg import expm, svd
from renormalizer import BasisHalfSpin, Model, Mpo, Mps
from renormalizer.model.model import heisenberg_ops
from renormalizer.mps.backend import USE_GPU
from renormalizer.mps.lib import contract_one_site
from renormalizer.mps.svd_qn import svd_qn
from renormalizer.mps.hop_expr import hop_expr
from renormalizer.lib import expm_krylov
from renormalizer.tn import BasisTree, TTNO, TTNS
from renormalizer.utils import EvolveConfig, EvolveMethod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    assert not USE_GPU
    assert args.repeats >= 3
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(20261203)
    np.random.seed(20261203)
    config = io.StringIO()
    with contextlib.redirect_stdout(config):
        np.show_config()
    result = {'metadata': {
        'commit': (subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
                   if shutil.which('git') else os.environ.get('AUDIT_SOURCE_COMMIT', 'unavailable')),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'hostname': platform.node(), 'python': platform.python_version(),
        'numpy': np.__version__, 'scipy': scipy.__version__,
        'module': renormalizer.__file__, 'blas': config.getvalue(),
        'lscpu': subprocess.check_output(['lscpu'], text=True),
        'affinity': sorted(os.sched_getaffinity(0)),
        'environment': {k: os.environ.get(k) for k in ['SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK',
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RENO_NUM_THREADS']},
        'seed': 20261203, 'warmups': 2, 'repeats': args.repeats,
        'rss_note': 'Process lifetime high-water RSS in KiB, not per-case allocation.'},
        'complete': False, 'cases': []}

    def save():
        args.output.write_text(json.dumps(result, indent=2))

    def bench(name, fn, check=None, details=None, profile=False):
        value = fn()
        checks = check(value) if check else {}
        fn()
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            value = fn()
            samples.append(time.perf_counter() - start)
        row = {'name': name, 'seconds': samples, 'median_s': statistics.median(samples),
               'min_s': min(samples), 'max_s': max(samples), 'checks': checks,
               'details': details or {}, 'process_peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        if profile:
            pr = cProfile.Profile()
            pr.runcall(fn)
            out = io.StringIO()
            pstats.Stats(pr, stream=out).strip_dirs().sort_stats('cumulative').print_stats(25)
            row['profile_cumulative'] = out.getvalue()
            out = io.StringIO()
            pstats.Stats(pr, stream=out).strip_dirs().sort_stats('tottime').print_stats(25)
            row['profile_self'] = out.getvalue()
        result['cases'].append(row)
        save()
        print(name, row['median_s'], flush=True)

    def compare(value, reference, tol=1e-10):
        error = float(np.linalg.norm(value-reference) / max(np.linalg.norm(reference), 1e-30))
        assert error < tol, error
        return {'relative_error': error}

    for dtype in [np.float64, np.complex128]:
        def arr(shape):
            a = rng.normal(size=shape)
            if dtype is np.complex128:
                a = a + 1j*rng.normal(size=shape)
            return a.astype(dtype)
        for m in [16, 64, 128]:
            e, a, w = arr((m, 4, m)), arr((m, 2, m)), arr((4, 2, 2, 4))
            ref = np.einsum('abc,adf,bdeg,ceh->fgh', e, a.conj(), w, a,
                            optimize=['einsum_path', (0, 1), (0, 2), (0, 1)])
            bench('environment_{}_m{}'.format(np.dtype(dtype).name, m),
                  lambda: contract_one_site(e, a, w, 'L'), lambda v: compare(v, ref),
                  {'m': m, 'physical': 2, 'mpo_bond': 4}, profile=m == 64)
            if m == 64:
                a = a[:, :, ::-1]
                ref = np.einsum('abc,adf,bdeg,ceh->fgh', e, a.conj(), w, a,
                                optimize=['einsum_path', (0, 1), (0, 2), (0, 1)])
                bench('environment_strided_{}'.format(np.dtype(dtype).name),
                      lambda: contract_one_site(e, a, w, 'L'), lambda v: compare(v, ref))
                right = arr((m, 4, m))
                bench('hop_plan_{}'.format(np.dtype(dtype).name), lambda: hop_expr(e, right, [w], a.shape))
                hop = hop_expr(e, right, [w], a.shape)
                href = np.einsum('abc,bdef,lfk,cek->adl', e, w, right, a, optimize=True)
                bench('hop_apply_{}'.format(np.dtype(dtype).name), lambda: hop(a), lambda v: compare(v, href))
        for sectors in [1, 8, 32]:
            n = 256
            ql = (np.arange(n) % sectors).reshape(-1, 1)
            qr = -ql
            a = arr((n, n))
            a[(ql + qr.T) != 0] = 0
            def check_svd(v):
                u, s, lqn, vt, _, rqn = v
                return compare((u*s) @ vt.T, a)
            bench('qn_svd_{}_q{}'.format(np.dtype(dtype).name, sectors),
                  lambda: svd_qn(a, ql, qr, np.array([0]), full_matrices=False), check_svd,
                  {'shape': [n,n], 'sectors': sectors, 'block_size': n//sectors}, profile=sectors == 32)
            if sectors == 8:
                bench('dense_svd_{}'.format(np.dtype(dtype).name), lambda: svd(a, full_matrices=False))
        n = 256
        h = arr((n,n)); h = (h+h.conj().T)/(2*np.sqrt(n))
        v = arr((n,)); v /= np.linalg.norm(v)
        ref = expm(-0.1j*h) @ v
        bench('krylov_{}'.format(np.dtype(dtype).name), lambda: expm_krylov(lambda x: h@x, -0.1j, v),
              lambda out: dict(compare(out[0], ref), iterations=int(out[1])), profile=True)

    # Heisenberg spin chains/trees, zero-valued spin QNs in this baseline.
    for n, m in [(8, 16), (12, 16)]:
        basis = [BasisHalfSpin(i) for i in range(n)]
        terms = heisenberg_ops(n)
        model = Model(basis, terms)
        bench('mpo_build_n{}'.format(n), lambda: Mpo(model), profile=n == 12)
        mpo = Mpo(model)
        mps = Mps.random(model, 0, m)
        tree = BasisTree.binary(basis)
        ttn = TTNS.random(tree, 0, m)
        ttno = TTNO(tree, terms)
        for kind, state, op in [('mps', mps, mpo), ('ttns', ttn, ttno)]:
            state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps)
            dense = state.todense().ravel() if kind == 'mps' else state.todense(basis).ravel()
            norm = float(np.linalg.norm(dense))
            energy = float(state.expectation(op).real)
            def evolve():
                return state.copy().evolve(op, 0.01)
            def check_evolve(out):
                d = out.todense().ravel() if kind == 'mps' else out.todense(basis).ravel()
                ne = abs(float(np.linalg.norm(d))-norm)
                ee = abs(float(out.expectation(op).real)-energy)
                assert ne < 1e-8 and ee < 1e-6, (ne, ee)
                checks = {'norm_drift': ne, 'energy_drift': ee}
                if n == 8:
                    exact = expm(-0.01j*mpo.todense()) @ dense
                    checks['exact_state_error'] = float(np.linalg.norm(d-exact))
                    assert checks['exact_state_error'] < 1e-3, checks
                return checks
            details = {'nspin': n, 'max_bond_requested': m, 'dt': 0.01,
                       'includes_copy': True, 'method': 'tdvp_ps',
                       'tensor_shapes': [list(x.shape) for x in state] if kind == 'mps' else [list(x.shape) for x in state.node_list]}
            bench('{}_expect_n{}'.format(kind,n), lambda: state.expectation(op))
            bench('{}_tdvp_n{}'.format(kind,n), evolve, check_evolve, details, profile=True)
    result['complete'] = True
    save()


if __name__ == '__main__':
    main()
