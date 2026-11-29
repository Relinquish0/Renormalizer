# -*- coding: utf-8 -*-

"""Final-state checkpointing for the sharded multiset run.

Saving the state after the last step lets a later job pick the evolution up
instead of repeating it, which matters here because a 29x29 run at m=64 costs
79 minutes per step and the queue's wall clock will cut it long before the
physics is finished.

Two things make this more than a call to ``MultisetMps.dump``:

* **The state is sharded.** From stage 3 each rank holds only its own alpha
  rows (plus a ghost halo), and ``msmps`` carries ``None`` everywhere else --
  the library's own ``dump`` would walk straight into those ``None`` entries.
  Each rank therefore writes only the rows it *owns*: the halo is a copy of
  another rank's rows, and writing it would duplicate ~71 GiB at 29x29.
* **It cannot be gathered.** The whole state is 343.8 GiB at 29x29 while a rank
  peaks at 377.8 GiB on a node that is already 97% full, so collecting it onto
  rank 0 to write one file is not an option.

The layout is one npz per electronic set plus a manifest, which is the same
shape ``MultisetMps.dump`` produces, so a checkpoint is also readable by the
stock single-process loader (via the absolute ``state_paths``) as long as the
whole state fits in one process.
"""

import json
import os

import numpy as np

from renormalizer.mps.mps import Mps
from renormalizer.utils.log import package_logger as logger

MANIFEST_NAME = "manifest.npz"


def _set_filename(alpha):
    return f"set{alpha:05d}.npz"


def dump_final_state(job, out_dir, layout, comm, rank, cfg=None):
    """Write the final multiset state into ``out_dir``, one file per set.

    Returns the manifest path on rank 0, ``None`` elsewhere.  Every rank writes
    its own rows in parallel; nothing is gathered.
    """
    os.makedirs(out_dir, exist_ok=True)
    comm.Barrier()

    ms_mps = job.latest_mps
    written = 0
    for alpha in layout.owned:
        mps = ms_mps.msmps[alpha]
        if mps is None:
            raise RuntimeError(
                f"rank {rank} does not hold alpha row {alpha} that it owns; "
                "the checkpoint would be incomplete"
            )
        mps.dump(os.path.join(out_dir, _set_filename(alpha)))
        written += 1

    counts = comm.gather(written, root=0)
    comm.Barrier()

    if rank != 0:
        return None

    total = sum(counts)
    n_electron = ms_mps.N_electron
    if total != n_electron:
        raise RuntimeError(
            f"checkpoint wrote {total} sets but the state has {n_electron}; "
            "the alpha partition does not cover every row"
        )

    files = [_set_filename(a) for a in range(n_electron)]
    manifest = os.path.join(out_dir, MANIFEST_NAME)
    np.savez(
        manifest,
        version="0.1",
        N_electron=n_electron,
        temperature=ms_mps.temperature.as_au(),
        method=ms_mps.method,
        # Relative names are what resume uses, so the checkpoint survives being
        # moved or copied; the absolute paths are only there so the stock
        # MultisetMps.load can read it in place.
        state_files=np.array(files, dtype=object),
        state_paths=np.array(
            [os.path.abspath(os.path.join(out_dir, f)) for f in files], dtype=object
        ),
        state_types=np.array(["Mps"] * n_electron, dtype=object),
        evolve_time=float(job.latest_evolve_time),
        evolve_times=np.array(job.evolve_times),
        mpi_size=len(counts),
    )
    with open(os.path.join(out_dir, "checkpoint.json"), "w") as handle:
        json.dump(
            {
                "n_electron": int(n_electron),
                "evolve_time": float(job.latest_evolve_time),
                "n_steps_done": len(job.evolve_times) - 1,
                "mpi_size": len(counts),
                "sets_per_rank": [int(c) for c in counts],
                "config": cfg.as_dict() if cfg is not None else None,
            },
            handle,
            indent=2,
        )
    logger.info(
        "checkpoint: wrote %d sets to %s at t=%.6f",
        total,
        out_dir,
        float(job.latest_evolve_time),
    )
    return manifest


def load_final_state(job, ckpt_dir, resident_alphas, rank):
    """Restore this rank's rows from a checkpoint and rewind ``job`` to it.

    Only ``resident_alphas`` are read -- the rows this rank owns plus its ghost
    halo -- so the memory profile of a resumed run matches a fresh one.  The
    partition is derived from the current rank count, not from the checkpoint,
    so a run may resume on a different number of ranks.
    """
    manifest = os.path.join(ckpt_dir, MANIFEST_NAME)
    if not os.path.exists(manifest):
        raise FileNotFoundError(f"no checkpoint manifest at {manifest}")
    npload = np.load(manifest, allow_pickle=True)

    n_electron = int(npload["N_electron"])
    ms_mps = job.latest_mps
    if n_electron != ms_mps.N_electron:
        raise ValueError(
            f"checkpoint has {n_electron} electronic sets but this run has "
            f"{ms_mps.N_electron}; the lattice does not match"
        )

    files = [str(f) for f in npload["state_files"].tolist()]
    init_model = ms_mps.init_model
    resident = set(int(a) for a in resident_alphas)
    for alpha in range(n_electron):
        if alpha in resident:
            ms_mps.msmps[alpha] = Mps.load(
                init_model, os.path.join(ckpt_dir, files[alpha])
            )
        else:
            ms_mps.msmps[alpha] = None

    t_resume = float(npload["evolve_time"])
    job.evolve_times = [t_resume]
    job.e_occupations_array = []
    job.process_mps(ms_mps)
    logger.info(
        "resumed from %s at t=%.6f (rank %d restored %d of %d sets)",
        ckpt_dir,
        t_resume,
        rank,
        len(resident),
        n_electron,
    )
    return t_resume
