"""Complete, reloadable multiset TTNS checkpoint, one file per electronic row.

Each MPI rank writes only its owned components. Raw tensors retain the
electronic amplitudes; components are never individually normalized. A final
manifest is published only after coverage and all writers' metadata agree.
"""
import hashlib
import json
import os
import shutil
import time as walltime
from pathlib import Path
import numpy as np
from mpi4py import MPI
import mpi_common as common
from holstein import HolsteinConfig, build_model
from holstein_tree import build_tree, topology
from renormalizer.tn import TTNS
from renormalizer.tn.node import TreeNodeTensor, copy_connection
from renormalizer.tn.multiset_ttn import MsTreeNodeTensor, MsTTNS
from renormalizer.utils import CompressConfig, CompressCriteria, EvolveConfig, EvolveMethod
from renormalizer.mps.backend import backend


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def save_complete(shard,cfg,directory,step,time,energy_offset,source_sha256):
    assert 0<=step<=cfg.nsteps and np.isclose(time,step*cfg.evolve_dt,rtol=0,atol=1e-12)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rankdir=directory/('rank%d'%common.RANK);rankdir.mkdir(exist_ok=True)
    state=shard.state;nodes=state.node_list
    populations=state.population()
    topo=topology(shard.tree,cfg.max_bonddim)
    topo_text=json.dumps(topo,indent=2)+'\n'
    topo_hash=hashlib.sha256(topo_text.encode()).hexdigest()
    coefficient=complex(state.coeff)
    entries=[]
    for local,alpha in enumerate(shard.layout.owned):
        minimum_free = float(os.getenv('CHECKPOINT_MIN_FREE_GIB', '0')) * 2**30
        while minimum_free and shutil.disk_usage(directory).free < minimum_free:
            # The Curie archive worker verifies and moves ONLY this job's new
            # checkpoint files; pause safely if it is unavailable.
            print(f'[checkpoint rank {common.RANK}] waiting for verified archive transfer: free disk below {minimum_free/2**30:g} GiB', flush=True)
            walltime.sleep(30)
        target=rankdir/('ttns_%06d.npz'%alpha)
        tmp=target.with_suffix('.npz.tmp')
        # All values here are views of one resident component or tiny metadata.
        # np.savez streams NPY entries; no complete-state stack/copy is made.
        arrays={'node_%d'%i:n.tensor[local] for i,n in enumerate(nodes)}
        arrays.update({'qn_%d'%i:n.qn for i,n in enumerate(nodes)})
        arrays.update(global_row=np.int64(alpha),node_count=np.int64(len(nodes)),
                      coefficient=np.asarray(coefficient),qntot=state.qntot,
                      step=np.int64(step),time=np.float64(time),energy_offset=np.float64(energy_offset),
                      config_json=np.asarray(json.dumps(cfg.as_dict())),topology_sha256=np.asarray(topo_hash))
        with tmp.open('wb') as f:
            np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
        del arrays
        tmp.replace(target)
        entries.append(dict(global_row=int(alpha),rank=common.RANK,
                            file=str(target.relative_to(directory)),bytes=target.stat().st_size,
                            sha256=digest(target),population=float(populations[local])))
        write_json(rankdir/'ready.json',dict(entries=entries,step=step,time=time))
    metadata=dict(entries=entries,topology_sha256=topo_hash,
                  node_shapes=[list(n.shape[1:]) for n in nodes],
                  bond_dims=list(state.bond_dims),coefficient=[coefficient.real,coefficient.imag])
    gathered=common.COMM.gather(metadata,root=0)
    if common.RANK==0:
        for item in gathered:
            for key in ('topology_sha256','node_shapes','bond_dims','coefficient'):
                assert item[key]==metadata[key],key
        files=sorted([entry for item in gathered for entry in item['entries']],key=lambda x:x['global_row'])
        assert [f['global_row'] for f in files]==list(range(cfg.n_sites))
        assert np.isclose(sum(f['population'] for f in files),1.,rtol=0,atol=1e-8)
        (directory/'topology.json').write_text(topo_text)
        manifest=dict(schema_version=1,complete=True,format='multiset_ttns_complete_components',
                      config=cfg.as_dict(),excitation='fc',temperature=0,
                      components=cfg.n_sites,nodes_per_component=len(nodes),
                      node_shapes=metadata['node_shapes'],bond_dims=metadata['bond_dims'],
                      coefficient=metadata['coefficient'],qntot=state.qntot.tolist(),
                      step=int(step),time=float(time),energy_offset=float(energy_offset),
                      phase_convention='stored exp(-i*(H-energy_offset)*time); physical phase exp(-i*energy_offset*time)',
                      topology_file='topology.json',topology_sha256=topo_hash,
                      rank_count=common.SIZE,total_bytes=sum(f['bytes'] for f in files),files=files,
                      source_sha256=source_sha256,
                      archive_destination=os.getenv('CHECKPOINT_ARCHIVE_DESTINATION'),
                      evolve_config=dict(method='tdvp_ps',adaptive=False),
                      compress_config=dict(criteria='fixed',max_bonddim=cfg.max_bonddim))
        write_json(directory/'manifest.json',manifest)
    common.COMM.Barrier()
    return directory/'manifest.json'


def read_manifest(directory):
    directory=Path(directory)
    manifest=json.loads((directory/'manifest.json').read_text())
    assert manifest['complete'] and manifest['schema_version']==1
    assert manifest['format']=='multiset_ttns_complete_components'
    assert [f['global_row'] for f in manifest['files']]==list(range(manifest['components']))
    assert digest(directory/manifest['topology_file'])==manifest['topology_sha256']
    return manifest


def restore_into(shard,cfg,directory,energy_offset):
    """Restore all resident rows in-place, avoiding a second full wavefunction.

    Ghost rows are read from their globally owned checkpoint files. This also
    permits a different MPI partition while preserving coefficients and phase.
    """
    directory=Path(directory)
    manifest=read_manifest(directory)
    assert manifest['config']==cfg.as_dict(), 'Checkpoint model differs from requested production model'
    assert manifest['energy_offset']==energy_offset
    topo=json.dumps(topology(shard.tree,cfg.max_bonddim),indent=2)+'\n'
    assert hashlib.sha256(topo.encode()).hexdigest()==manifest['topology_sha256']
    assert list(shard.state.bond_dims)==manifest['bond_dims']
    nodes=shard.state.node_list
    for local,alpha in enumerate(shard.layout.resident):
        path=checked_file(directory,manifest,alpha,True)
        with np.load(path,allow_pickle=False) as data:
            assert int(data['global_row'])==alpha
            assert int(data['step'])==manifest['step'] and float(data['time'])==manifest['time']
            assert complex(data['coefficient'])==complex(*manifest['coefficient'])
            assert data['topology_sha256'].item()==manifest['topology_sha256']
            assert json.loads(data['config_json'].item())==cfg.as_dict()
            assert np.array_equal(data['qntot'],shard.state.qntot)
            for i,node in enumerate(nodes):
                value=data['node_%d'%i]
                assert value.dtype==np.complex128 and value.shape==node.tensor[local].shape
                assert np.array_equal(data['qn_%d'%i],node.qn)
                node.tensor[local]=value
    set_configs(shard.state,cfg,manifest,False)
    shard.state._population_cache=None
    p=shard.population()
    assert np.allclose(p,[entry['population'] for entry in manifest['files']],rtol=0,atol=1e-12)
    assert abs(p.sum()-1)<1e-8
    common.COMM.Barrier()
    return manifest


def rebuild(directory,manifest):
    assert np.dtype(backend.complex_dtype)==np.dtype(np.complex128), 'Load with the 64-bit backend to preserve complex128 tensors'
    data=manifest['config']
    cfg=object.__new__(HolsteinConfig)
    for name in ('nrow','ncol','omega_0','g','nu_max','max_bonddim','evolve_dt','nsteps','initial_site','periodic'):
        setattr(cfg,name,data[name])
    cfg.j=data['J']
    cfg.mode_frequencies=data['mode_frequencies']
    cfg.mode_couplings=data['mode_couplings']
    model=build_model(cfg)
    basis=[b for b in model.basis if not b.is_electron]
    tree=build_tree(basis,cfg.nrow,cfg.ncol,cfg.max_bonddim)
    assert topology(tree,cfg.max_bonddim)==json.loads((Path(directory)/manifest['topology_file']).read_text())
    return cfg,tree


def checked_file(directory,manifest,alpha,verify):
    if not 0<=alpha<manifest['components']:raise IndexError(alpha)
    entry=manifest['files'][alpha];path=Path(directory)/entry['file']
    path.resolve().relative_to(Path(directory).resolve())
    assert path.stat().st_size==entry['bytes']
    if verify:assert digest(path)==entry['sha256'],str(path)
    return path


def set_configs(state,cfg,manifest,physical_phase):
    state.compress_config=CompressConfig(CompressCriteria.fixed,max_bonddim=cfg.max_bonddim)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
    state.coeff=complex(*manifest['coefficient'])
    if physical_phase:state.coeff*=np.exp(-1j*manifest['energy_offset']*manifest['time'])


def load_component(directory,alpha,verify=True,physical_phase=False):
    """Load one complete electronic component without normalizing it."""
    directory=Path(directory);manifest=read_manifest(directory);cfg,tree=rebuild(directory,manifest)
    path=checked_file(directory,manifest,int(alpha),verify)
    with np.load(path,allow_pickle=False) as f:
        assert int(f['global_row'])==alpha and int(f['node_count'])==len(tree)
        assert f['topology_sha256'].item()==manifest['topology_sha256']
        assert int(f['step'])==manifest['step'] and float(f['time'])==manifest['time']
        assert complex(f['coefficient'])==complex(*manifest['coefficient'])
        assert float(f['energy_offset'])==manifest['energy_offset']
        assert json.loads(f['config_json'].item())==manifest['config']
        assert np.array_equal(f['qntot'],np.asarray(manifest['qntot']))
        nodes=[]
        for i,shape in enumerate(manifest['node_shapes']):
            tensor=f['node_%d'%i];qn=f['qn_%d'%i]
            assert list(tensor.shape)==shape and tensor.dtype==np.complex128
            assert qn.shape[0]==shape[-1]
            nodes.append(TreeNodeTensor(tensor,qn))
    state=TTNS(tree,root=copy_connection(tree.node_list,nodes))
    set_configs(state,cfg,manifest,physical_phase)
    info=dict(global_row=int(alpha),step=manifest['step'],time=manifest['time'],
              energy_offset=manifest['energy_offset'],physical_phase=physical_phase)
    return state,info


def load_multiset(directory,rows=None,verify=True,physical_phase=False):
    """Load all components or a selected set into native batched MsTTNS.

    Full loading requires approximately the saved tensor size in host RAM.
    Arrays are filled one component at a time, without first collecting a
    second complete list of TTNS objects.
    """
    directory=Path(directory);manifest=read_manifest(directory);cfg,tree=rebuild(directory,manifest)
    rows=list(range(manifest['components'])) if rows is None else [int(r) for r in rows]
    assert rows and len(set(rows))==len(rows)
    arrays=[np.empty((len(rows),)+tuple(s),dtype=np.complex128) for s in manifest['node_shapes']]
    qns=None
    for slot,alpha in enumerate(rows):
        with np.load(checked_file(directory,manifest,alpha,verify),allow_pickle=False) as f:
            assert int(f['global_row'])==alpha and f['topology_sha256'].item()==manifest['topology_sha256']
            assert int(f['node_count'])==len(tree)
            assert int(f['step'])==manifest['step'] and float(f['time'])==manifest['time']
            assert complex(f['coefficient'])==complex(*manifest['coefficient'])
            assert float(f['energy_offset'])==manifest['energy_offset']
            assert np.array_equal(f['qntot'],np.asarray(manifest['qntot']))
            assert json.loads(f['config_json'].item())==manifest['config']
            if qns is None:qns=[f['qn_%d'%i].copy() for i in range(len(tree))]
            for i,array in enumerate(arrays):
                value=f['node_%d'%i]
                assert list(value.shape)==manifest['node_shapes'][i] and value.dtype==np.complex128
                assert np.array_equal(qns[i],f['qn_%d'%i])
                array[slot]=value
    nodes=[MsTreeNodeTensor(a,q) for a,q in zip(arrays,qns)]
    state=MsTTNS(tree,nset=len(rows),root=copy_connection(tree.node_list,nodes))
    set_configs(state,cfg,manifest,physical_phase)
    assert state.bond_dims==manifest['bond_dims']
    return state,dict(global_rows=rows,step=manifest['step'],time=manifest['time'],
                      energy_offset=manifest['energy_offset'],physical_phase=physical_phase)
