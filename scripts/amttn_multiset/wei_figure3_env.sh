ROOT=/home/225010024/renormalizer-cpp-audit/figure3-mpi-host-20261207
SOURCE_REPO=$ROOT/repo
PY=$ROOT/venv/bin/python
DEV_PREFIX=$ROOT/venv
export CUDA_HOME=/home/software/cuda/12.4 CUDA_PATH=/home/software/cuda/12.4
export MPI_HOME=/home/software/mpi/openmpi/4.1.6-gcc-10.2.0
export GCC_HOME=/home/software/gcc/10.2.0
export MKLROOT=/home/share/software/oneapi/mkl/2025.1
export PATH="$DEV_PREFIX/bin:$MPI_HOME/bin:$GCC_HOME/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_HOME/lib:$GCC_HOME/lib64:/home/software/gcc/gmp/6.3.0/lib:/home/software/gcc/mpc/1.3.0/lib:/home/software/gcc/mpfr/4.2.1/lib:$MKLROOT/lib:$CUDA_HOME/lib64:/home/225010024/miniconda3/envs/reno/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD=/home/225010024/miniconda3/envs/reno/lib/libstdc++.so.6
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTHONPYCACHEPREFIX=/tmp/225010024-figure3-pycache NUMBA_CACHE_DIR=/tmp/225010024-figure3-numba
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 RENO_NUM_THREADS=4
export MKL_THREADING_LAYER=GNU RENO_LOG_LEVEL=30 RENO_QN_BACKEND=python RENO_MULTISET_CORE=python RENO_CONTRACTION_BACKEND=python
export CUPY_ACCELERATORS=cub OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
unset RENO_FP32 DISPLAY AMTTN_MANAGED_ALLOC
