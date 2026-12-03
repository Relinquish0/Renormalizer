# Native Core implementation work

Requested acceptance:

- Owned CPU/CUDA Tensor storage and views; persistent charge-labelled BlockSparseTensor.
- Native local operators, Hermitian Krylov and complete single-site MPS TDVP-PS sweep (the FMO path), with no Python callbacks inside native Krylov/sweep.
- A common heterogeneous block-vector/operator execution structure for Multiset and multiple GPUs; integrate the existing Multiset reference implementation and verify coupled operations against it.
- Final example/fmo.py comparison at chi=64 on one V100: original model and algorithm, dt=160, total time=40000 (250 steps). Keep setup, evolution and observation/I/O timings distinct and compare trajectories.

The user explicitly chose to preserve the original FMO coupling matrix. Do not symmetrize it. Verify the actual operator's Hermiticity and report the result separately from compatibility/performance.

Do not describe Python/CuPy resident execution as a completed native C++ sweep. Native and fallback paths must be reported separately. Do not mark an item complete based only on an interface or untested prototype.

Implementation checkpoints (pending):

1. C++ owned storage / CUDA context / dense and block operations, ownership tests.
2. Native local operator and Krylov numerical tests.
3. Native MPS sweep and Python boundary adapter; QN, norms, trajectories.
4. Multiset reference integration and shared native coupled execution on 1/2 GPUs.
5. Full FMO protocol, original Python vs C++ Core, chi=64, one V100.

Existing scientific checkouts/environments on Curie and SAI remain reference resources.
