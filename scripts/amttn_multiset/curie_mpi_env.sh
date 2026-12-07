ROOT=/curie-home/zengjj/renormalizer-cpp-audit/amttn-mpi-host-20261207
SOURCE_REPO=$ROOT/repo
DEV_REPO=/curie-home/zengjj/Renormalizer-cpp
DEV_PREFIX=/curie-home/zengjj/.conda/envs/renormalizer-cpp
PY=$DEV_PREFIX/bin/python
export CUDA_HOME=/software/devtools/nvidia/cuda-12.4.1
export MPI_HOME=/software/devtools/openmpi/4.1.8-gnu-13.3.0
export PATH="$MPI_HOME/bin:$CUDA_HOME/bin:$DEV_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_HOME/lib:$CUDA_HOME/lib64:$DEV_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$DEV_PREFIX/lib/libstdc++.so.6"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0 RENO_LOG_LEVEL=30
export MPLBACKEND=Agg
unset DISPLAY
export PYTHONPYCACHEPREFIX=/tmp/zengjj-mpi-host-pycache NUMBA_CACHE_DIR=/tmp/zengjj-mpi-host-numba
export RENO_QN_BACKEND=python RENO_CONTRACTION_BACKEND=python RENO_MULTISET_CORE=python
export OMPI_MCA_btl=self,vader,tcp OMPI_MCA_pml=ob1
export OMPI_MCA_btl_vader_single_copy_mechanism=cma
unset RENO_FP32 AMTTN_MANAGED_ALLOC
