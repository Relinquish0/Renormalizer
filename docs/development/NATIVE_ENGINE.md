# Owned native engine

This optional extension adds a C++ execution boundary alongside the existing
Python implementation. It does not replace the Python model classes or require
CUDA for the normal Python installation.

## Implemented boundaries

| Area | Native implementation | Python boundary retained |
| --- | --- | --- |
| Tensor storage | Shared RAII allocation, CPU/CUDA context, reshape/transpose views, copies, contraction, gather/scatter | NumPy import/export and CUDA array interface |
| BlockSparseTensor | Charge-labelled persistent blocks backed by the same Tensor storage; block contraction and device transfer | Initial charge metadata |
| Local propagation | LocalOperator, compiled pairwise GraphOperator, Hermitian Lanczos exponential | Model construction and one-time local graph preparation |
| Complete sweep | Fixed-step, single-site MPS/MpDm TDVP-PS; both sweep directions, environments, QR/RQ, reverse propagation, normalization | Initial import and optional snapshot/observables after each complete step |
| Complete TTNS sweep | Explicit matched fixed-SVD singleset mode; native environments, both half-sweeps, SVD and Lanczos; zero QN and fixed ranks | Model/shape-plan import and independent observation snapshots |
| Multiset | Common BlockVector/CoupledOperator, heterogeneous block sizes, per-set CPU/GPU placement, native coupled Krylov | Existing Multiset MPS/tree traversal, QR and property APIs |

The complete MPS sweep has no Python matvec or per-site callbacks. Its dense
work arrays and persistent QN blocks use the same ownership model. Local
contractions currently materialize dense work arrays from blocks; this is not
an entirely block-sparse sweep. MPS QR/RQ uses CPU LAPACK with explicit transfers;
the small tridiagonal eigensolve also runs on CPU. The earlier CuPy GPU-QN
experiment remains separately available; it is not silently substituted here.

Storage and contraction support float32/64 and complex64/128. Native Krylov,
QR and MPS propagation currently compute in complex128. Two-site PS2,
adaptive/time-dependent evolution and disk-backed states are outside this
engine's current boundary. Use the Python API for
those paths. Unsupported explicit native requests raise errors.

The [complete native TTNS sweep](NATIVE_TTNS_SWEEP.md) preserves the matched
fixed-SVD/Lanczos policy on GPU and CPU. Nonzero-QN TTNS and the normal QR policy
retain the original Python route. The
[earlier 5x5 TTNS benchmark](LATTICE5_NATIVE_COMPARISON.md) exercises native
GraphOperator contractions with the original Python TTNS sweep, SVD and Lanczos
policy. It does not measure a complete native TTNS sweep.

## Build

The regular package/install path is unchanged. Build this optional extension on
a Linux CUDA host with an explicit development interpreter and an LP64 library
providing both CBLAS and LAPACK:

```bash
cmake -S cpp -B build/engine \
  -DPython_EXECUTABLE="$DEVELOPMENT_PYTHON" \
  -DRENO_BLAS_LIBRARY="$LP64_BLAS_LAPACK_LIBRARY" \
  -DRENO_BUILD_CUDA_ENGINE=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine -j2
cmake --install build/engine --prefix "$DEVELOPMENT_CHECKOUT"
```

The SAI validation uses CUDA 12.4.1, pybind11 2.13.6 and the LP64 OpenBLAS
distributed with SciPy 1.10.1. CPU-only builds retain the existing `_native`
contraction/QN extension without enabling `RENO_BUILD_CUDA_ENGINE`.

## Persistent native MPS

```python
from renormalizer._core.engine import NativeMps, available

if available():
    state = NativeMps.from_python(mps, mpo, device=0)
    for _ in range(nsteps):
        state.step(dt)               # complete, normalized, in-place C++ step
        snapshot = state.to_python() # independent copy for existing properties
else:
    for _ in range(nsteps):
        mps = mps.evolve(mpo, dt)     # unchanged Python fallback
```

`copy()` shares immutable native site blocks until a step replaces them;
For the validated full-native FMO reproduction, pass `arithmetic="reference"`
and use the build/runtime requirements in `FMO_SINGLESET_NATIVE.md`.
`evolve(dt)` returns a stepped copy. An exception during a native step restores
the previous native state. `to_python()` never returns writable aliases into
that state. The imported MPS must have its canonical/QN center at the endpoint
consistent with its sweep direction. Initial forbidden-QN entries are rejected.
Snapshots freeze the state, QN metadata and coefficient at one step boundary;
the facade serializes its `step`, `copy` and snapshot capture operations.

Each Context owns its CUDA stream and a bounded allocation cache (512 MiB).
Views keep their Storage and Context alive. CUDA import copies and synchronizes
the producer; CUDA export synchronizes the native stream and advertises a
read-only view. Consumers must honor that contract. NumPy export always copies.
These are explicit boundary synchronizations, not asynchronous zero-copy imports.
Context memory counters describe native allocations and explicit bulk transfers;
they exclude CuPy's allocations and some scalar BLAS/control transfers.

## Multiset and multiple devices

The reference modules were imported from `feature/R178-multiset` at
`5bcc0b4432210711d847b063e8e7e1c21ff8b86c`. Unrelated branch-wide changes to TTNS
random initialization, packaging and other algorithms were not merged.
The Multiset branch's Krylov tolerances (rtol=1e-8, atol=1e-10) are scoped to
Multiset; the existing MPS defaults (1e-5, 1e-8) remain unchanged.

```bash
export RENO_MULTISET_CORE=native
export RENO_MULTISET_DEVICES=0,1
```

`RENO_MULTISET_CORE=python` is the default. `auto` warns and falls back when the
extension is unavailable; `native` fails explicitly. Devices may be one ordinal
for all sets, or one per set; -1 means CPU. Ordinals refer to the GPUs exposed by
the scheduler. No environment variable makes an unallocated GPU available.

Both legacy Multiset MPS/MpDm and MsTTNS local solves use the same compiled
operator/vector interface. Each coupled matvec accumulates contributions on its
target device and reuses a transferred source within that matvec. Native
BlockVector also supports sets with different shapes; the imported reference
tree's batched local path still requires its existing compatible layout groups.
The current implementation uses a single process, CUDA peer-copy APIs and host
scalar reductions. It does not claim concurrent multi-GPU speedup, NCCL/MPI
distribution or an entirely GPU-resident Multiset tree.

Shape-only contraction paths and device contexts are bounded caches. Call
`renormalizer._core.multiset.clear_execution_cache()` to release them between
independent workloads. Numerical environment arrays are never cached by a
shape-only key.

## Validation and FMO protocol

`scripts/validate_native_engine.slurm` runs owned-storage, complex contraction,
QN conservation, local Krylov, complete MPS/MpDm real/imaginary-time trajectories,
failure rollback and Multiset tests. Submit with `--gpus-per-node=2` to exercise
actual cross-device copies and coupled trajectories. Single-GPU runs skip only
the two explicitly dual-device tests.

`scripts/validate_native_fallback.slurm` verifies CPU-only fallback and imported
Multiset behavior in the isolated Curie environment. The existing CPU PS/PS2,
Krylov and planning-cache suite remains in `validate_resident_cpu.slurm`.

Recorded checks: SAI job 3208914 passed 45 native tests, 11 Multiset reference
tests, 11 native Multiset tests and the 3-test dual-device reference subset.
Job 3211425 additionally verified snapshot canonical-center/direction metadata.
Curie jobs 444366 and 444369 passed the 59-test existing CPU regression selection
and the 14-test fallback/Multiset selection respectively. This is a targeted
validation set, not a claim that every repository test or every TDVP method
has migrated to C++.

`scripts/benchmark_fmo_native.slurm` compares the isolated Python baseline at
`875c181d496e6c30dd943562b1d26787e5961181` with the native engine on the same
allocated V100. The harness executes the original `example/fmo.py`, changing
only chi=32 to chi=64. The full run has 252 MPS sites, 35 phonons per molecule,
dt=160 and 250 steps. Both paths use the same saved initial state and retain
energy, electron/phonon occupations, bond entropy and output each step.
Initialization, native import, propagation (including snapshots), observations,
output and full evolution workload are recorded separately. The complete run
includes the first step; it is not a steady-state kernel microbenchmark.

The original FMO matrix is preserved as requested. The actual full MPO has a
nonzero Hermiticity defect: the electronic product-state matrix elements for
reordered molecules 4 and 6 are 12 and 11 cm^-1. Therefore this is a comparison
against the original example's behavior under its original Lanczos assumptions,
not a validation that the example Hamiltonian is Hermitian. Separate Hermitian
models test the native numerical implementation.

The optional `arithmetic="reference"` mode now passes the full singleset FMO
comparison with 250 native steps and zero Python startup. It requires
`RENO_REFERENCE_ARITHMETIC=ON` and the pinned CuPy/NumPy/V100 runtime described
in [the full-native report](FMO_SINGLESET_NATIVE.md). It calls native CUB,
OpenBLAS and complex-exp entry points, without Python callbacks in the sweep.
Standard arithmetic and the Python fallback are retained; this compatibility
mode is not enabled for MpDm or Multiset. Earlier tests are retained in
[the historical report](NATIVE_FMO_RESULTS.md). The
[pyTTN source review](PYTTN_NATIVE_REVIEW.md) distinguishes transferable
storage/execution patterns from changes to the numerical algorithm.
