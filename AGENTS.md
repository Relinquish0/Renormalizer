# Development scope

- Work in this repository on `cpp-core` or a task branch based on it.
- Curie checkout: `/curie-home/zengjj/Renormalizer-cpp`.
- Curie Python: `/curie-home/zengjj/.conda/envs/renormalizer-cpp/bin/python`.
- The production checkout `/curie-home/zengjj/Renormalizer` and environment
  `/curie-home/zengjj/.conda/envs/renormalizer` are reference resources. Do not
  change their files, Git configuration, branches, or installed packages.
- Specify the development interpreter explicitly in installation and test commands.
  Run `scripts/verify_environment.py --expected-prefix
  /curie-home/zengjj/.conda/envs/renormalizer-cpp` before numerical tests.
- Keep the Python API and reference implementation available during migration.
  Verify migrated kernels against that implementation, including complex values,
  numerical precision, noncontiguous arrays, and QN conservation as applicable.
- Audit the actual checkout before implementing the roadmap. The setup baseline
  has `renormalizer/mps/backend.py`; it does not have the backend/context/factory
  architecture described in the earlier discussion.
- Use small module changes and measured benchmarks. Do not rewrite the complete
  tensor network library or switch packaging systems in one change.
- Keep research outputs, credentials, environments, and compiled artifacts out of Git.

See `docs/development/SETUP.md` for provenance and the next task.

## SAI GPU validation (authorized 2026-12-03)

- SSH host: `c1.sai.ai-4s.com` (use the existing SSH configuration).
- Independent checkout: `/org/cuhksz-shuaizhigang/zengjj/Renormalizer-cpp`.
- Explicit test interpreter: `/org/cuhksz-shuaizhigang/zengjj/renormalizer-cpp-gpu-env/bin/python`.
- This venv inherits the existing `miniforge3/envs/reno` dependency stack; install
  new project/test packages only into the venv. Treat the original SAI
  `Renormalizer` checkout and `miniforge3/envs/reno` environment as read-only.
- Run GPU work in a Slurm GPU allocation, not the login node. Use the site's
  supplied GPU template; it prohibits specifying CPU/memory allocation flags.
- Verify the SAI editable import and prefix with `scripts/verify_environment.py`
  before numerical tests, using the SAI prefix above.
