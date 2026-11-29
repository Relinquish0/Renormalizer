"""Check the installed runtime: python doctor.py [--gpu] [--mpi-size N]."""
import argparse
import hashlib
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

SPADE_SHA256 = 'af537a0cab60d2933569d01d35e60bec72a4465f19ff215a84ec58eac1ac0cad'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cuda-libraries', action='store_true', help='Check CUDA libraries without requiring an allocated GPU')
    parser.add_argument('--mpi-size', type=int, default=1)
    parser.add_argument('--skip-spade', action='store_true')
    args = parser.parse_args()
    for name in ['numpy', 'scipy', 'h5py', 'qutip', 'pandas', 'yaml', 'sympy',
                 'opt_einsum', 'print_tree', 'openpyxl', 'psutil']:
        module = importlib.import_module(name)
        print(name, getattr(module, '__version__', 'available'))
    from mpi4py import MPI
    if MPI.COMM_WORLD.size != args.mpi_size:
        raise RuntimeError('MPI launcher and mpi4py do not agree on the process count.')
    print('MPI:', MPI.Get_library_version().strip('\0\n'))
    if args.cuda_libraries:
        import ctypes
        import cupy
        for name in ['libcudart.so.12', 'libnvrtc.so.12', 'libcublas.so.12', 'libcusolver.so.11']:
            ctypes.CDLL(str(Path(sys.prefix)/'lib'/name))
        print('CUDA libraries: available; run check --gpu on an allocated GPU to test execution')
    if args.gpu:
        import cupy as cp
        value = cp.linalg.qr(cp.eye(4, dtype=cp.complex128))[0]
        assert cp.allclose(value.conj().T @ value, cp.eye(4)).item()
        print('CUDA:', cp.cuda.runtime.runtimeGetVersion(), 'CuPy:', cp.__version__)
    if not args.skip_spade:
        binary = Path(os.environ.get('SPADE_BINARY') or shutil.which('spade') or '')
        if not binary.is_file() or hashlib.sha256(binary.read_bytes()).hexdigest() != SPADE_SHA256:
            raise RuntimeError('Activate the bundled SPADE runtime; its seed hook uses the archived executable.')
        libraries = subprocess.run(['ldd', str(binary)], check=True, capture_output=True, text=True).stdout
        if 'not found' in libraries:
            raise RuntimeError(libraries)
        if shutil.which('gdb') is None:
            raise RuntimeError('gdb is required by the archived Surface-hopping seed hook.')
        if shutil.which('time') is None or shutil.which('flock') is None:
            raise RuntimeError('GNU time and the Linux flock utility are required by the array runner.')
        print('SPADE: exact binary and all linked libraries verified')
    print('Runtime checks passed.')


if __name__ == '__main__':
    main()
