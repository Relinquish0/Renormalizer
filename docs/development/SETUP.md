# Independent development setup

Prepared on 2026-12-03. Repository:
https://github.com/Relinquish0/renormalizer-cpp (private), default branch `cpp-core`.

This file records the original setup. Current native development is on
`core/native-execution`; see [engine API](NATIVE_ENGINE.md),
[FMO validation](NATIVE_FMO_RESULTS.md) and [pyTTN review](PYTTN_NATIVE_REVIEW.md).
The tracked Multiset reference has now been integrated. The latest singleset
FMO validation uses all 250 native steps with zero Python startup, through
the optional pinned reference-arithmetic mode; see [the full-native results](FMO_SINGLESET_NATIVE.md).
Python remains the default path.
The [matched 5x5 TTNS comparison](LATTICE5_NATIVE_COMPARISON.md) records the
earlier local-contraction boundary separately from the complete native MPS sweep.
The subsequent [complete singleset TTNS sweep](NATIVE_TTNS_SWEEP.md) now executes
the matched fixed-SVD/Lanczos policy in C++, with Python fallback retained.
The latest [workspace/layout report](TTNS_WORKSPACE_LAYOUT.md) records singleset
GPU optimizations and matched comparisons with the latest public GitHub mainline
and pyTTN, on `codex/ttns-workspace-layout`.

## Source provenance

The imported `master` and initial `cpp-core` point to
`190c65bf4368526ca515f9397f0e9be7762e06c6` (`Update README.md`).
The imported history also includes `feature/R178-multiset` at
`5bcc0b4432210711d847b063e8e7e1c21ff8b86c`.
The initial C++ workspace uses the master baseline; it does not merge the
Multiset branch. Review that branch separately when planning Multiset support.

At setup, the production checkout was on `feature/R178-multiset` at
`544d59146246b33021e3fbec7fc99080a4d012e0`, three commits behind its remote.
It contained uncommitted research files; these were not copied into the new
repository. There were no uncommitted changes under `renormalizer/`, `setup.py`,
or `pyproject.toml`. The production checkout and environment remain separate.

## Locations

| Purpose | Source | Python environment |
| --- | --- | --- |
| Production reference | `/curie-home/zengjj/Renormalizer` | `/curie-home/zengjj/.conda/envs/renormalizer` |
| Development | `/curie-home/zengjj/Renormalizer-cpp` | `/curie-home/zengjj/.conda/envs/renormalizer-cpp` |

The local Windows checkout is
`C:\Users\ADMIN\Documents\ChatGPT\renormalizer-cpp`.
The checkouts are independent clones with separate Git object stores.
`origin` is the private repository; `upstream` is the public
`shuaigroup/Renormalizer` repository. Fetching upstream does not modify the
working files; review and integrate upstream changes on a task branch.

The environment was cloned from production with:

```bash
/software/devtools/anaconda3/bin/conda create \
  --prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp \
  --clone /curie-home/zengjj/.conda/envs/renormalizer --offline -y
```

The cloned editable installation initially points to production. Reinstalling
from the new checkout is required before using it. On Curie:

```bash
cd /curie-home/zengjj/Renormalizer-cpp
/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python \
  -m pip install -e . --no-deps --no-build-isolation
/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python \
  scripts/verify_environment.py \
  --expected-prefix /curie-home/zengjj/.conda/envs/renormalizer-cpp
```

The import and editable metadata must both point to the development checkout.
Use the explicit interpreter above in Slurm scripts as well. `conda activate
renormalizer-cpp` is optional for interactive work.

The Python distribution and import name remain `renormalizer` for compatibility;
separate environments provide isolation. The initial Python is 3.8.20, with
NumPy 1.24.3 and SciPy 1.10.1. No runtime dependency upgrades are part of setup.
The imported build requirement `setuptools>=77` is incompatible with Python 3.8;
this branch uses `setuptools>=64,<76` and license metadata compatible with it.
The cloned environment already contains setuptools 75.1.0.

## Setup verification

Verified on Curie on 2026-12-03:

- The original interpreter imports
  `/curie-home/zengjj/Renormalizer/renormalizer/__init__.py`.
- The development interpreter imports
  `/curie-home/zengjj/Renormalizer-cpp/renormalizer/__init__.py`.
- Each environment's `direct_url.json` independently points to its own checkout.
- The environment verifier rejects the production interpreter before importing
  the package when the development prefix is expected.
- All distributions inherited from production retain their versions. Only the
  development environment received pytest 6.2.5 and its test dependencies
  (attrs 25.3.0, iniconfig 2.1.0, pluggy 1.5.0, py 1.11.0, toml 0.10.2).
- The following CPU selection passed: **53 tests, 7.17 seconds**. It covers
  backend tolerances, physical basis operators, quantities, and real/complex
  Krylov propagation. The existing basis tests emit SciPy derivative deprecation
  warnings. Full-suite, GPU, and distributed validation were not performed.

```bash
cd /curie-home/zengjj/Renormalizer-cpp
RENO_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  /curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python -m pytest -q \
  renormalizer/mps/tests/test_backend.py \
  renormalizer/model/tests/test_basis.py \
  renormalizer/utils/tests/test_quantity.py \
  renormalizer/lib/tests/test_krylov.py
```

The configured Tsinghua pip mirror did not supply pytest during setup. Installing
the test runner from the official index succeeded:

```bash
/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python \
  -m pip install --index-url https://pypi.org/simple pytest==6.2.5
```

## Local and remote Git workflow

Local direct SSH to GitHub timed out during setup. The local `curie` remote
points to the development checkout and can fetch code over the working SSH
connection. Do not push to its currently checked-out branch. For local edits,
push a task branch, then fast-forward or merge it from the Curie checkout:

```powershell
git switch -c task/my-change
# edit and commit locally
git push curie HEAD:refs/heads/task/my-change
```

Then on Curie, after checking that the checkout is clean:

```bash
cd /curie-home/zengjj/Renormalizer-cpp
git switch task/my-change
# run verification and tests using the development Python
git push -u origin task/my-change
```

## Next development task at initial setup (historical)

Perform an architecture and performance audit before implementing kernels.
Inspect `mps/matrix.py`, `mps/svd_qn.py`, `mps/lib.py`, `mps/hop_expr.py`,
`mps/backend.py`, `tn/tree.py`, and `tn/time_evolution.py`. The initial checkout
does not contain `renormalizer/backend/` or `mps/block_env.py`; do not assume
the earlier conversation's proposed architecture already exists.

Record call paths, memory ownership, QN conventions, CPU/GPU conversions, and
representative numerical and timing baselines. Compare the Multiset branch
without merging it blindly. Then propose a small CPU C++17/CMake/pybind11
prototype with an explicit Python fallback. Measure the first contraction
kernel against NumPy for correctness and runtime before migrating a sweep.
Native extension packaging and GPU/distributed support are later decisions.
