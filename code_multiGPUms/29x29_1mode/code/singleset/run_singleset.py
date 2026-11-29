"""Resumable, population-only singleset TDVP-PS calculation."""

import json
import os
import time
from pathlib import Path

import numpy as np

from holstein import Config, build_model
from renormalizer.mps import Mpo, Mps
from renormalizer.mps.backend import USE_GPU
from renormalizer.transport import ChargeDiffusionDynamics, InitElectron
from renormalizer.utils import CompressConfig, CompressCriteria, EvolveConfig, EvolveMethod, Quantity
from renormalizer.utils.log import package_logger as logger


class PopulationDynamics(ChargeDiffusionDynamics):
    """Keep only the observable recorded in the multiset 29x29 run."""

    def __init__(self, *args, resume_metadata=None, **kwargs):
        self.resume_metadata = resume_metadata
        super().__init__(*args, **kwargs)

    def init_mps(self):
        if self.resume_metadata is None:
            return super().init_mps()
        self.mpo = Mpo(self.model, offset=Quantity(self.resume_metadata["energy_offset"]))
        state = Mps.load(self.model, self.resume_metadata["state_path"])
        state.compress_config = self.compress_config
        state.evolve_config = self.evolve_config
        return state

    def process_mps(self, mps):
        occupations = np.asarray(np.real_if_close(mps.e_occupations), dtype=float)
        if occupations.shape != (self.model.mol_num,):
            raise ValueError("Wrong occupation array size")
        self.e_occupations_array.append(occupations)
        logger.info("e occupations: %s", occupations)


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temporary, path)


def result_stem(cfg, output_dir):
    dt_tag = f"{cfg.evolve_dt:g}".replace(".", "p")
    end_tag = f"{cfg.nsteps * cfg.evolve_dt:g}".replace(".", "p")
    return output_dir / f"{cfg.nrow}x{cfg.ncol}_m{cfg.max_bonddim}_dt{dt_tag}_t{end_tag}_singleset"


def write_results(job, cfg, output_dir, step, model_seconds, setup_seconds, evolve_seconds, status):
    times = np.asarray(job.evolve_times, dtype=float)
    occupations = np.asarray(job.e_occupations_array, dtype=float)
    if len(times) != step + 1 or occupations.shape != (step + 1, cfg.nrow * cfg.ncol):
        raise ValueError("Time and population records are inconsistent")
    stem = result_stem(cfg, output_dir)
    temporary = Path(str(stem) + ".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, time_series=times, e_occupations=occupations,
                 model_seconds=model_seconds, setup_seconds=setup_seconds,
                 evolve_seconds=evolve_seconds)
    os.replace(temporary, Path(str(stem) + ".npz"))
    atomic_json(Path(str(stem) + "_summary.json"), {
        "config": cfg.as_dict(), "method": "singleset tdvp_ps", "gpu": bool(USE_GPU),
        "model_seconds": model_seconds, "setup_seconds": setup_seconds,
        "evolve_seconds": evolve_seconds, "steps_done": step,
        "latest_time": float(times[-1]), "population_sum": float(occupations[-1].sum()),
        "status": status,
    })
    print(f"step {step}/{cfg.nsteps}, t={times[-1]:.6f}, norm_population={occupations[-1].sum():.10f}, evolve_seconds={evolve_seconds:.1f}", flush=True)


def checkpoint(job, cfg, output_dir, step):
    # A numbered state and a manifest written last keep the previous checkpoint
    # usable if the job is interrupted during np.savez.
    state_path = output_dir / f"checkpoint_step{step:04d}.npz"
    job.latest_mps.dump(str(state_path))
    if not state_path.is_file() or state_path.stat().st_size == 0:
        raise IOError(f"MPS checkpoint was not written: {state_path}")
    manifest = output_dir / "checkpoint.json"
    old = json.loads(manifest.read_text()) if manifest.exists() else None
    atomic_json(manifest, {
        "config": cfg.as_dict(), "step": step,
        "state_path": str(state_path.resolve()),
        "energy_offset": float(job.mpo.offset),
    })
    if old and old["state_path"] != str(state_path.resolve()):
        Path(old["state_path"]).unlink(missing_ok=True)


def main():
    cfg = Config()
    output_dir = Path(os.environ.get("OUTPUT_DIR", Path(__file__).resolve().parents[2] / "result" / "singleset")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resume = os.environ.get("RESUME", "0") == "1"
    manifest = output_dir / "checkpoint.json"
    resume_metadata = json.loads(manifest.read_text()) if resume else None
    if resume_metadata:
        if resume_metadata["config"] != cfg.as_dict():
            raise ValueError("Checkpoint model/evolution settings differ from this run")
        start_step = int(resume_metadata["step"])
    else:
        start_step = 0
    if not USE_GPU and os.environ.get("REQUIRE_GPU", "1") == "1":
        raise RuntimeError("GPU backend is unavailable")
    print(f"singleset 29x29; GPU={USE_GPU}; start_step={start_step}; config={cfg.as_dict()}", flush=True)

    t0 = time.perf_counter()
    model = build_model(cfg)
    model_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, guess_dt=cfg.evolve_dt)
    compress_config = CompressConfig(CompressCriteria.fixed, max_bonddim=cfg.max_bonddim)
    # The reference multiset run uses FC, zero temperature and no startup substeps.
    job = PopulationDynamics(model, evolve_config=evolve_config,
                             compress_config=compress_config, init_electron=InitElectron.fc,
                             stop_at_edge=False, rdm=False, resume_metadata=resume_metadata)
    setup_seconds = time.perf_counter() - t0
    if resume_metadata:
        result_path = Path(str(result_stem(cfg, output_dir)) + ".npz")
        with np.load(result_path) as saved:
            old_times = saved["time_series"].copy()
            old_pop = saved["e_occupations"].copy()
            evolve_seconds = float(saved["evolve_seconds"])
        if len(old_times) < start_step + 1 or not np.isclose(old_times[start_step], start_step * cfg.evolve_dt):
            raise ValueError("Saved populations do not match the checkpoint")
        job.evolve_times = old_times[:start_step + 1].tolist()
        job.e_occupations_array = list(old_pop[:start_step + 1])
    else:
        evolve_seconds = 0.0
        write_results(job, cfg, output_dir, 0, model_seconds, setup_seconds, 0.0, "running")
        checkpoint(job, cfg, output_dir, 0)

    for step in range(start_step + 1, cfg.nsteps + 1):
        t0 = time.perf_counter()
        job.evolve(evolve_dt=cfg.evolve_dt, nsteps=1)
        evolve_seconds += time.perf_counter() - t0
        write_results(job, cfg, output_dir, step, model_seconds, setup_seconds,
                      evolve_seconds, "ok" if step == cfg.nsteps else "running")
        checkpoint(job, cfg, output_dir, step)
        deadline = float(os.getenv('REPRO_JOB_END_EPOCH','inf'))
        segment = int(os.getenv('REPRO_SEGMENT_STEPS','0'))
        if step < cfg.nsteps and (deadline-time.time() < float(os.getenv('RECOVERY_MARGIN_SECONDS','14400')) or (segment and step-start_step >= segment)):
            atomic_json(output_dir/'manifest.json', dict(complete=True,step=step))
            atomic_json(output_dir/'continuation_request.json', dict(checkpoint=str(output_dir),step=step,resume_kind='singleset_mps'))
            return
    atomic_json(output_dir/'progress.json', dict(status='complete',steps_done=cfg.nsteps,latest_time=cfg.nsteps*cfg.evolve_dt))


if __name__ == "__main__":
    main()
