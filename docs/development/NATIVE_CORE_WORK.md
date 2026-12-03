# Native Core implementation work

Requested acceptance:

- Owned CPU/CUDA Tensor storage and views; persistent charge-labelled BlockSparseTensor.
- Native local operators, Hermitian Krylov and complete single-site MPS TDVP-PS sweep (the FMO path), with no Python callbacks inside native Krylov/sweep.
- A common heterogeneous block-vector/operator execution structure for Multiset and multiple GPUs; integrate the existing Multiset reference implementation and verify coupled operations against it.
- Final example/fmo.py comparison at chi=64 on one V100: original model and algorithm, dt=160, total time=40000 (250 steps). Keep setup, evolution and observation/I/O timings distinct and compare trajectories.

The user explicitly chose to preserve the original FMO coupling matrix. Do not symmetrize it. Verify the actual operator's Hermiticity and report the result separately from compatibility/performance.

Do not describe Python/CuPy resident execution as a completed native C++ sweep. Native and fallback paths must be reported separately. Do not mark an item complete based only on an interface or untested prototype.

Implementation checkpoints:

1. Implemented/tested: C++ owned storage / CUDA context / dense and block operations, ownership tests.
2. Implemented/tested on small systems: native local operator and Krylov.
3. Implemented/tested on small systems: native MPS/MpDm sweep and Python boundary; QN, real/imaginary time, rollback.
4. Implemented/tested: Multiset reference integration and shared native coupled local execution on 1/2 GPUs. Tree traversal remains Python.
5. Singleset FMO all-native acceptance passed in job 3223390: 250 C++ steps, zero Python startup, identical 251-point observables and all 252 final tensors, 1.297x full-workload speedup. This uses the explicit, pinned reference-arithmetic mode; standard/Python paths remain available. See FMO_SINGLESET_NATIVE.md. Multiset was outside this follow-up's scope.

Existing scientific checkouts/environments on Curie and SAI remain reference resources.
