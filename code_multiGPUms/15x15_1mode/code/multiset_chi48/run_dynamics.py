"""Holstein FC binary multiset TTNS, one MPI rank per isolated GPU."""
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE / 'source'))
sys.path.insert(0, str(CODE))
import mpi_common as common
common.configure_rank_gpu()
if common.RANK:
    os.environ['RENO_LOG_LEVEL'] = '30'

import hashlib
import json
import platform
import time
import traceback
import numpy as np
from mpi4py import MPI
import mpi4py
from renormalizer.mps.backend import USE_GPU, xp
from renormalizer.utils import CompressConfig, CompressCriteria, EvolveConfig, EvolveMethod
from renormalizer.utils.log import package_logger as logger
from renormalizer.tn import multiset_time_evolution as evolution
from holstein import HolsteinConfig, build_model
from holstein_tree import build_tree, split_hamiltonian, topology
import ttn_memory
ttn_memory.install()
import mpi_krylov_patch as krylov
krylov.install_patch()
from sharded_tree import ShardedTree
from resources import Probe
import checkpoint

COMM, RANK, SIZE = common.COMM, common.RANK, common.SIZE


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def provenance():
    hashes = {str(p.relative_to(CODE)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in CODE.rglob('*') if p.is_file() and p.suffix in ('.py', '.sh', '.slurm')}
    return dict(source_sha256=hashes, python=platform.python_version(), mpi4py=mpi4py.__version__,
                mpi=MPI.Get_library_version(), ranks=SIZE,
                visible_gpus=COMM.allgather(os.environ.get('CUDA_VISIBLE_DEVICES')),
                numpy=np.__version__, cupy=xp.__version__ if USE_GPU else None)


def main():
    out = Path(os.environ['OUTPUT_DIR']); out.mkdir(parents=True, exist_ok=True)
    cfg = HolsteinConfig()
    cpu = os.getenv('RENO_NO_GPU') == '1'
    if not cpu:
        assert USE_GPU and SIZE == int(os.getenv('EXPECTED_MPI_RANKS','4'))
        assert SIZE in (4,8)
        assert xp.cuda.runtime.getDeviceCount() == 1 and os.getenv('RENO_GPU') == '0'
        assert (cfg.nrow, cfg.ncol) == (15, 15)
        assert cfg.max_bonddim == 48 and cfg.nu_max == 64
        assert cfg.mode_frequencies == [1.] and cfg.j == 1.
        assert np.allclose(np.square(cfg.mode_couplings), [4.], rtol=0, atol=1e-14)
        assert cfg.evolve_dt == .02 and cfg.nsteps == 500 and not cfg.periodic
        assert cfg.initial_site == 112
        a = xp.eye(32, dtype=xp.complex128); xp.linalg.qr(a); del a
        xp.get_default_memory_pool().free_all_blocks()
    assert np.isclose(cfg.as_dict()['total_reorganization_energy'], 4., rtol=0, atol=1e-14)
    assert np.isclose(cfg.as_dict()['total_huang_rhys_factor'], 4., rtol=0, atol=1e-14)
    proof = provenance()
    if not cpu:
        # GPU UUIDs may repeat across different hosts only if the launcher
        # supplied local ordinal IDs, so verify the actual UUID and host pair.
        devices = COMM.allgather((platform.node(), xp.cuda.runtime.getDeviceProperties(0)['pciBusID']))
        assert len(set(devices)) == SIZE
    if RANK == 0:
        write_json(out / 'provenance.json', proof)
        logger.info('%s FC Holstein binary multiset TTNS production; config=%s', cfg.tag, cfg.as_dict())
        logger.info('no-copy=True; maximum tree bond capacity chi=%d; segmented Krylov initial=%d growth=%d',
                    cfg.max_bonddim, krylov.BLOCK_SIZE, krylov.GROWTH_STEP)
    probe = Probe(out)
    probe.record('imports')
    start = time.perf_counter()
    basis, models, offset = split_hamiltonian(build_model(cfg))
    tree = build_tree(basis, cfg.nrow, cfg.ncol, cfg.max_bonddim)
    topo = topology(tree, cfg.max_bonddim)
    if not cpu:
        assert topo['nodes'] == 2*cfg.n_sites-1 and topo['leaves'] == cfg.n_sites
        assert topo['edge_dimensions'] == sorted(set([min(cfg.nu_max, cfg.max_bonddim), cfg.max_bonddim])) and topo['maximum_children'] == 2
    if RANK == 0:
        write_json(out / 'topology.json', topo)
        logger.info('binary tree: nodes=%d leaves=%d depth=%d edge dimensions=%s; FC energy offset=%.12f',
                    topo['nodes'], topo['leaves'], topo['depth'], topo['edge_dimensions'], offset)
        logger.info('Hamiltonian: J=1, OBC, T=0, FC center=%d; H_ph=sum_m omega_m*n_m; H_eph=-sum_m g_m*omega_m*n_e*(b_m+b_m^dagger)', cfg.initial_site)
        logger.info('Modes: frequencies=%s couplings=%s local states=%d occupation=0..%d; internal chi=%d, leaf chi=%d; dt=%g final t=%g; complete checkpoints at t=5 and t=10', cfg.mode_frequencies, cfg.mode_couplings, cfg.nu_max, cfg.nu_max-1, cfg.max_bonddim, min(cfg.nu_max,cfg.max_bonddim), cfg.evolve_dt, cfg.nsteps*cfg.evolve_dt)
        logger.info('Coupling invariants: one mode, omega=1, g=2; S=g^2=4, lambda=g^2*omega=4')
        logger.info('TREE START: one phonon leaf per site; spatial binary nodes connect site regions')
        for desc in topo['nodes_description']:
            logger.info('TREE %s', json.dumps(desc, sort_keys=True))
        logger.info('TREE END')
    probe.record('model-built')
    if RANK == 0:
        logger.info('Allocating resident state and sparse local TTNO; max chi=%d, per-mode d=%d', cfg.max_bonddim, cfg.nu_max)
    shard = ShardedTree(tree, models, cfg.n_sites, cfg.max_bonddim, cfg.initial_site)
    shard.state.compress_config = CompressConfig(CompressCriteria.fixed, max_bonddim=cfg.max_bonddim)
    shard.state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, adaptive=False)
    del models
    rows = COMM.gather(dict(owned=shard.layout.n_owned, ghost=shard.layout.n_ghost,
                            resident=shard.layout.n_resident), root=0)
    if RANK == 0:
        logger.info('row partition per rank: %s; setup seconds=%.3f', rows, time.perf_counter() - start)
    history, times, populations = [], [0.], [shard.population()]
    dims = list(shard.state.bond_dims)
    start_step=0
    resume_path=os.environ.get('RESUME_FROM','')
    if resume_path:
        import io
        import shutil
        resume_path=Path(resume_path).resolve()
        manifest=checkpoint.restore_into(shard,cfg,resume_path,offset)
        start_step=manifest['step']
        parent_run=resume_path.parent.parent
        files=list(parent_run.glob('*msttns*.npz'))
        assert len(files)==1,files
        with np.load(io.BytesIO(files[0].read_bytes()),allow_pickle=False) as old:
            assert json.loads(old['config_json'].item())==cfg.as_dict()
            assert np.array_equal(old['bond_dims'],dims)
            times=old['time_series'][:start_step+1].tolist()
            populations=[row.copy() for row in old['e_occupations'][:start_step+1]]
        assert len(times)==start_step+1 and times[-1]==manifest['time']
        assert np.allclose(populations[-1],shard.population(),rtol=0,atol=1e-12)
        history=json.loads((parent_run/'step_stats.json').read_text())[:start_step]
        assert len(history)==start_step and history[-1]['step']==start_step
        if RANK==0:
            # Immutable complete checkpoint files can share inodes on this FS;
            # no second 85-GiB copy is materialized during continuation.
            dest=out/'checkpoints'/resume_path.name
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():shutil.copytree(resume_path,dest)
            write_json(out/'resumed_from.json',dict(directory=str(resume_path),step=start_step,time=times[-1]))
            logger.info('Restored complete global wavefunction and history: step=%d, t=%g',start_step,times[-1])
        COMM.Barrier()
    step_number = [start_step]

    def report(label, env=None):
        rec = probe.record(label, shard, env)
        records = COMM.gather(rec, root=0)
        if RANK == 0:
            logger.info('[mem/%s] host current/peak GiB per rank=%s/%s (RSS sum %.3f); GPU used GiB per rank=%s; pool GiB=%s',
                        label, [round(x['current']['host_rss_gib'], 3) for x in records],
                        [round(x['current']['host_hwm_gib'], 3) for x in records],
                        sum(x['current']['host_rss_gib'] for x in records),
                        [round(x['current']['gpu_device_used_gib'], 3) for x in records],
                        [round(x['current']['gpu_pool_reserved_gib'], 3) for x in records])
            write_json(out / ('memory_' + label + '.json'), records)
        return records

    def observer(state, operator, env):
        if step_number[0] == 1:
            report('first-environment', env)
    evolution.ENVIRONMENT_OBSERVER = observer
    local_stats = dict(calls=0, maximum_iterations=0, largest_node_elements=0)
    local_interval = int(os.getenv('LOCAL_LOG_INTERVAL','256'))
    def local_observer(kind, inode, shape, iterations):
        local_stats['calls'] += 1
        local_stats['maximum_iterations'] = max(local_stats['maximum_iterations'], int(iterations))
        elements = int(np.prod(shape[1:]))
        first_larger = elements > local_stats['largest_node_elements']
        local_stats['largest_node_elements'] = max(elements, local_stats['largest_node_elements'])
        if first_larger or local_stats['calls'] % local_interval == 0:
            records = COMM.gather(probe.record('local-%d' % local_stats['calls'], shard), root=0)
            if RANK == 0:
                write_json(out/'local_progress.json', dict(step=step_number[0], kind=kind, inode=int(inode),
                           shape=list(shape), iterations=int(iterations), **local_stats,
                           basis_capacity_peak=krylov.STATS.max_basis_rows, memory=records))
                logger.info('Local solve %d: step=%d inode=%d kind=%s j=%d max_j=%d capacity=%d GPU GiB=%s',
                            local_stats['calls'], step_number[0], inode, kind, iterations,
                            local_stats['maximum_iterations'], krylov.STATS.max_basis_rows,
                            [round(x['sampled_peak']['gpu_device_used_gib'], 3) for x in records])
    evolution.LOCAL_PROBLEM_OBSERVER = local_observer
    report('after-setup')
    stem = '%s_fc_1mode_g2_msttns_m%d_nu%d_dt0p02' % (cfg.tag, cfg.max_bonddim, cfg.nu_max)
    yy, xx = np.indices((cfg.nrow, cfg.ncol)); y0, x0 = divmod(cfg.initial_site, cfg.ncol)
    r2 = ((yy-y0)**2 + (xx-x0)**2).ravel()

    def save(status):
        if RANK:
            return
        occ = np.asarray(populations)
        tmp = out / (stem + '.tmp.npz')
        np.savez(tmp, time_series=np.asarray(times), e_occupations=occ,
                 r_square=occ @ r2, rmsd=np.sqrt(np.maximum(0, occ @ r2)),
                 excitation='fc', config_json=json.dumps(cfg.as_dict()),
                 ansatz='binary_multiset_ttns', bond_dims=np.asarray(dims), energy_offset=offset)
        tmp.replace(out / (stem + '.npz'))
        write_json(out / 'progress.json', dict(status=status, steps_done=len(history), latest_time=times[-1],
                   config=cfg.as_dict(), krylov_max_ever=krylov.STATS.max_iterations,
                   basis_capacity_peak=krylov.STATS.max_basis_rows, uniform_edge_dimensions=sorted(set(dims[1:]))))
        write_json(out / 'step_stats.json', history)
    checkpoint_manifests = {}
    if resume_path:
        checkpoint_manifests[resume_path.name]=str(out/'checkpoints'/resume_path.name/'manifest.json')
    save('running')
    for step in range(start_step+1, cfg.nsteps + 1):
        step_number[0] = step
        COMM.Barrier(); tic = time.perf_counter()
        shard.evolve(cfg.evolve_dt)
        elapsed = time.perf_counter() - tic
        assert shard.state.bond_dims == dims
        p = shard.population()
        assert np.isfinite(p).all() and np.allclose(p.sum(), 1, atol=1e-8, rtol=0)
        times.append(step * cfg.evolve_dt); populations.append(p)
        stat = shard.state.evolve_config.stat
        history.append(dict(step=step, time=times[-1], wall_seconds=elapsed,
                            krylov_minmax=[int(x) for x in stat.minmax], krylov_mean=float(stat.mean),
                            krylov_nobs=int(stat.nobs), basis_capacity_peak=krylov.STATS.max_basis_rows,
                            population_sum=float(p.sum()), state_identity_preserved=True))
        report('step-%d' % step)
        if RANK == 0:
            logger.info('TDVP-PS Krylov space: minmax=%s mean=%.6f nobs=%d capacity_peak=%d', stat.minmax, stat.mean, stat.nobs, krylov.STATS.max_basis_rows)
            logger.info('step %d complete, time cost %.3f s, t=%.2f; population sum %.12f; no-copy=True; maximum edge chi=%d',
                        step, elapsed, times[-1], p.sum(), cfg.max_bonddim)
        if any(np.isclose(times[-1], target, rtol=0, atol=1e-12) for target in (5., 10.)):
            save('checkpointing')
            label = 't%d' % round(times[-1])
            if RANK == 0:
                logger.info('Saving complete global wavefunction at t=%g: all %d components, %d nodes per component', times[-1], cfg.n_sites, len(shard.tree))
            manifest = checkpoint.save_complete(shard, cfg, out/'checkpoints'/label,
                                                step, times[-1], offset, proof['source_sha256'])
            checkpoint_manifests[label] = str(manifest)
            if RANK == 0:
                write_json(out/'checkpoint_index.json', checkpoint_manifests)
                logger.info('Complete wavefunction saved at t=%g; manifest=%s', times[-1], manifest)
        save('running')
        deadline=float(os.environ.get('REPRO_JOB_END_EPOCH',os.environ.get('WT_JOB_END_EPOCH',os.environ.get('SLURM_JOB_END_TIME','inf'))))
        margin=float(os.environ.get('RECOVERY_MARGIN_SECONDS','14400'))
        segment=int(os.getenv('REPRO_SEGMENT_STEPS','0'))
        if step<cfg.nsteps and (deadline-time.time()<margin or (segment and step-start_step>=segment)):
            save('checkpointing')
            manifest=checkpoint.save_complete(shard,cfg,out/'checkpoints'/('recovery_%06d'%step),
                                              step,times[-1],offset,proof['source_sha256'])
            save('continuation_required')
            if RANK==0:
                write_json(out/'continuation_request.json',dict(checkpoint=str(manifest.parent),
                            step=step,time=times[-1],source_run=str(out),config=cfg.as_dict()))
                logger.info('Saved recovery checkpoint before time limit; continuation required at step %d',step)
            probe.close()
            return
    save('checkpointing')
    save('complete')
    report('final')
    if RANK == 0:
        write_json(out / 'summary.json', dict(ok=True, steps=cfg.nsteps, latest_time=times[-1],
                   wall_seconds=time.perf_counter()-start, all_edges_chi=cfg.max_bonddim,
                   resumed_step=start_step, restart_from=str(resume_path) if resume_path else None,
                   krylov_max=krylov.STATS.max_iterations, basis_capacity_peak=krylov.STATS.max_basis_rows,
                   checkpoint_manifests=checkpoint_manifests,saved_components=cfg.n_sites))
    probe.close()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        path = Path(os.getenv('OUTPUT_DIR', '.')); path.mkdir(parents=True, exist_ok=True)
        (path / ('error_rank%d.txt' % RANK)).write_text(traceback.format_exc())
        traceback.print_exc()
        if SIZE > 1:
            COMM.Abort(1)
        raise
