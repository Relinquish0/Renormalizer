"""Expose one allocated GPU to each local MPI rank before backend import."""
import os
import sys

rank = next((int(os.environ[key]) for key in
             ("OMPI_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MV2_COMM_WORLD_LOCAL_RANK")
             if key in os.environ), 0)
visible = [item.strip() for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
if visible:
    os.environ["CUDA_VISIBLE_DEVICES"] = visible[rank % len(visible)]
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
os.environ["RENO_GPU"] = "0"
os.execv(sys.executable, [sys.executable, "-u", *sys.argv[1:]])
