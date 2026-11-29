#!/usr/bin/env python3
"""Audit and reduce actual SPADE output. No Python dynamics solver is used."""
import argparse, ast, csv, datetime, hashlib, json, math, os, re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
CODE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SPADE_CASE_ROOT',str(Path(__file__).resolve().parents[2]))).resolve()
N=15; S=N*N; CENTER=S//2
MODEL=json.loads((ROOT/'result/model_manifest.json').read_text())['model']
M=len(MODEL['mode_frequencies'])
Y,X=np.indices((N,N));R2=((X-N//2)**2+(Y-N//2)**2).ravel()
def save(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def sections(path):
    result={};section=None
    for raw in path.read_text().splitlines():
        line=raw.split('#')[0].strip()
        if not line:continue
        if line.startswith('&'):section=line[1:];result[section]=[]
        elif line=='/':section=None
        elif section:result[section].append(line)
    return result

def read(path):
    with path.open() as h:
        assert h.readline().split()==['time','au'],str(path)
    data=np.loadtxt(path,skiprows=4,ndmin=2)
    if not np.isfinite(data).all():raise ValueError(f'Nonfinite data: {path}')
    return data

def audit_runtime(run):
    text=(run/'Ham.out').read_text();e,n=text.split('# The electronic part')[1].split('# The nuclear part')
    actual_e=[(int(i),int(j),formula.lower()) for _,i,j,formula in re.findall(r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s*$',e)]
    actual_n={int(i):formula.lower() for i,formula in re.findall(r'(?m)^\s*(\d+)\s+(\S+)\s*$',n)}
    sec=sections(run/'HAM');expected_e=[];expected_n={}
    for line in sec['electronic_part']:
        seq,fn,i,j,*args=line.split()
        formula=f'{args[1]}*idof_{args[0]}+{args[2]}' if fn=='x' else args[0]
        expected_e.append((int(i),int(j),formula.lower()))
    for line in sec['nuclear_part']:
        i,fn,dof,k,shift,c=line.split();assert fn=='sh'
        expected_n[int(i)]=f'0.5D0*{k}*(idof_{dof}-{shift})**2+{c}'.lower()
    assert sorted(actual_e)==sorted(expected_e),(actual_e[:3],expected_e[:3])
    assert actual_n==expected_n
    save(run/'ham_audit.json',dict(status='passed',electronic_functions=len(actual_e),nuclear_functions=len(actual_n)))

def audit():
    m=json.loads((ROOT/'result/model_manifest.json').read_text());cfg=m['model']
    for p,h in m['source_files_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    for stage in ('smoke','production'):
        base=CODE/'inputs/fc'/stage;sec=sections(base/'HAM')
        par={a.strip():float(b) for a,b in (s.split('=') for s in sec['parameters'])}
        j=np.zeros((S,S));alpha=np.zeros((S,M*S));offset=np.zeros(S)
        for line in sec['electronic_part']:
            _,fn,i,k,*args=line.split();i=int(i)-1;k=int(k)-1
            if fn=='x':
                assert i==k
                mode=int(args[0])-1;alpha[i,mode]+=par[args[1]];offset[i]+=par[args[2]]
            else:
                assert fn=='const' and i>k;j[i,k]=j[k,i]=par[args[0]]
        want=np.zeros((S,S))
        for r in range(N):
            for c in range(N):
                i=r*N+c
                for k in ([i+N] if r+1<N else [])+([i+1] if c+1<N else []):want[i,k]=want[k,i]=1
        assert np.array_equal(j,want) and np.allclose(offset,4,atol=1e-14)
        expected=np.zeros_like(alpha)
        for i in range(S):
            for mode,(g,w) in enumerate(zip(cfg['mode_couplings'],cfg['mode_frequencies'])):expected[i,M*i+mode]=-np.sqrt(2)*g*w**1.5
        assert np.allclose(alpha,expected,rtol=0,atol=1e-14)
        assert len(sec['dofs'])==len(sec['nuclear_part'])==M*S
        for i,line in enumerate(sec['dofs']):
            mode=i%M;w=cfg['mode_frequencies'][mode]
            assert line==f'{i+1} mass 0.0 0.0 (sigmax=sq{mode},sigmap=sp{mode})'
            assert sec['nuclear_part'][i]==f'{i+1} sh {i+1} k{mode} 0.0 0.0'
            assert abs(par[f'k{mode}']-w*w)<1e-14
            assert abs(par[f'sq{mode}']**2-1/(2*w))<1e-14 and abs(par[f'sp{mode}']**2-w/2)<1e-14
        ctrl=dict(re.findall(r'(?m)^([A-Za-z_]+)\s*=\s*([^\n#]+)',(base/'CTRL').read_text()))
        assert int(ctrl['n_level'])==S and int(ctrl['init_state'])==CENTER+1
        assert int(ctrl['nstep'])==int(ctrl['nsnap'])==500 and float(ctrl['dt'])==.02
        assert int(ctrl['naver'])==(8 if stage=='smoke' else 1000)
        for key,val in {'method_init_xv':'GAUSS','init_dist':'FROZEN','method_MD':'RK4','method_QD':'LD','method_SH':'FSSH','method_DC':'NO','method_bath':'NO','method_relax':'NO'}.items():assert ctrl[key].strip()==val
    result=dict(status='passed',n_sites=S,n_nuclear_modes=M*S,n_bonds=420,mode_frequencies=cfg['mode_frequencies'],mode_couplings=cfg['mode_couplings'],total_lambda=4,total_S=4,dt=.02,nstep=500,final_time=10,continuous_coordinate_hamiltonian_matched=True,spade_quantum_cutoff_supported=False)
    save(ROOT/'result/input_audit.json',result);print(json.dumps(result,indent=2))

def batch(run,output):
    run=Path(run).resolve();out=Path(output).resolve()
    m=json.loads((ROOT/'result/model_manifest.json').read_text())
    assert ROOT/'result' in out.parents
    ctrl=dict(re.findall(r'(?m)^([A-Za-z_]+)\s*=\s*([^\n#]+)',(run/'CTRL').read_text()))
    count=int(ctrl['naver']);assert count in (8,1000)
    assert int(ctrl['n_level'])==S and int(ctrl['nstep'])==int(ctrl['nsnap'])==500
    seed=json.loads((run/'rng_seed.json').read_text());assert seed['status']=='injected'
    log=(run/'spade.log').read_text();assert '-----  END  -----' in log and 'Input error' not in log
    audit_runtime(run)
    times=np.arange(501)*.02
    values={k:read(run/f'{k}_aver.out') for k in ['csit','psit','MSD_c','MSD_p','IPR_c','IPR_p','TE','KE','xsit','vsit']}
    for k,v in values.items():assert v.shape[0]==501 and np.allclose(v[:,0],times,rtol=0,atol=1e-7),k
    p=values['csit'][:,1:];psit=values['psit'][:,1:]
    assert p.shape==psit.shape==(501,S)
    normerr=float(np.max(abs(p.sum(axis=1)-1)));assert normerr<1e-6 and p.min()>=-1e-9
    assert np.max(abs(psit.sum(axis=1)-1))<1e-6
    assert abs(p[0,CENTER]-1)<1e-7 and np.sum(np.delete(p[0],CENTER))<1e-7
    msd=p@R2;msderr=float(np.max(abs(msd-values['MSD_c'][:,1])))
    assert msderr<1e-5
    q=np.loadtxt(run/'init_x.out',skiprows=4,ndmin=2)[:,1:]
    v=np.loadtxt(run/'init_v.out',skiprows=4,ndmin=2)[:,1:]
    assert q.shape==v.shape==(count,M*S) and np.isfinite(q).all() and np.isfinite(v).all()
    hashes=np.asarray([list(hashlib.sha256(np.concatenate([a,b]).tobytes()).digest()) for a,b in zip(q,v)],dtype=np.uint8)
    assert len({bytes(h) for h in hashes})==count
    energy=[];energy_indices=[]
    for f in sorted(run.glob('TE_traj*.out')):
        a=read(f);assert a.shape==(501,5) and np.allclose(a[:,0],times,rtol=0,atol=1e-7)
        energy.append(a[:,1]);energy_indices.append(int(f.stem.split('traj')[1]))
    assert len(energy)==(count if count==8 else 10)
    drift=np.max(abs(np.asarray(energy)-np.asarray(energy)[:,0,None]),axis=1)
    result={'status':'passed','n_trajectories':count,'n_times':501,'final_time':10.,'normal_termination':True,'max_population_sum_error':normerr,'msd_output_max_absolute_difference':msderr,'initial_center_population':float(p[0,CENTER]),'initial_q_mean':float(q.mean()),'initial_q_variance':float(q.var()),'initial_v_mean':float(v.mean()),'initial_v_variance':float(v.var()),'unique_initial_samples':count,'energy_diagnostic_trajectories':len(energy),'max_sampled_energy_drift':float(drift.max()),'time_step_convergence_established':False,'population_stderr_estimator':'independent batch means (computed only when aggregating multiple production batches)'}
    arrays={'time_series':times,'e_occupations':p,'psit':psit,'msd':msd,'rmsd':np.sqrt(msd),'mean_trajectory_ipr':values['IPR_c'][:,1],'mean_TE':values['TE'][:,1],'initial_q':q,'initial_v':v,'initial_phase_sha256':hashes,'sampled_TE':np.asarray(energy),'sampled_TE_indices':energy_indices,'n_trajectories':count,'nrow':N,'ncol':N,'mode':'fc','mode_couplings':m['model']['mode_couplings'],'J':1.,'mode_frequencies':m['model']['mode_frequencies']}
    if count==8:
        traj=np.stack([read(run/f'csit_traj{i}.out')[:,1:] for i in range(1,count+1)])
        assert traj.shape==(count,501,S) and np.isfinite(traj).all()
        assert np.max(abs(traj.sum(axis=2)-1))<1e-6
        result['trajectory_average_max_error']=float(np.max(abs(traj.mean(axis=0)-p)))
        assert result['trajectory_average_max_error']<1e-7
        arrays['e_occupations_stderr']=traj.std(axis=0,ddof=1)/np.sqrt(count)
    np.savez_compressed(out/'spade_populations.npz',**arrays)
    save(out/'validation.json',result);print(json.dumps(result,indent=2))

def seconds_from_resource(path):
    text=path.read_text();match=re.search(r'Elapsed \(wall clock\) time.*: (\S+)\s*$',text,re.M)
    sec=0.
    for a in match.group(1).split(':'):sec=sec*60+float(a)
    return sec,float(re.search(r'User time \(seconds\): ([\d.]+)',text).group(1))+float(re.search(r'System time \(seconds\): ([\d.]+)',text).group(1))

def estimate(run):
    run=Path(run).resolve();records={}
    for threads in (1,4):
        p=run/f'threads_{threads}';m=json.loads((p/'run_metadata.json').read_text());val=json.loads((p/'validation.json').read_text())
        assert m['status']=='validated' and val['status']=='passed'
        wall,cpu=seconds_from_resource(p/'resource_usage.txt')
        records[str(threads)]={'seed_words':m['seed_words'],'trajectories':8,'spade_wall_seconds':wall,'cpu_seconds':cpu,'seconds_per_trajectory':wall/8,'cpu_seconds_per_trajectory':cpu/8,'maximum_sampled_energy_drift':val['max_sampled_energy_drift'],'node':m['node']}
    # Production does not write every population trajectory. Use measured 1-thread
    # full-Hamiltonian/full-time benchmark, with conservative throughput margins.
    with np.load(run/'threads_1/spade_populations.npz') as one,np.load(run/'threads_4/spade_populations.npz') as four:
        same_initial_phase_space=bool(np.array_equal(one['initial_q'],four['initial_q']) and np.array_equal(one['initial_v'],four['initial_v']))
        thread_max_error=float(np.max(abs(one['e_occupations']-four['e_occupations'])))
        # SPADE also makes clock-dependent random draw skips: equal initial seeds
        # do not imply the same trajectories. This is only a throughput comparison.
    per=records['1']['seconds_per_trajectory'];total=per*1000000
    result={'status':'measured_small_sample_estimate','model':'15x15 2-mode lambda4 S4 FC, dt=.02, t=10','trajectories':1000000,'benchmark_path':str(run),'measurements':records,'thread_comparison_scope':'throughput only; clock-dependent draw skipping prevents bitwise replay','thread_comparison_same_initial_phase_space':same_initial_phase_space,'thread_population_max_absolute_difference':thread_max_error,'rng_seed_control_verified':True,'selected_threads_per_batch':1,'batch_size':1000,'batches':1000,'max_concurrent_batches':128,'projected_single_core_hours':total/3600,'runtime_scenarios_hours':{str(c):{'ideal':total/(3600*c),'planning_range':[total/(3600*c)*1.2,total/(3600*c)*2.0]} for c in [32,64,128,256]},'queue_wait_included':False,'limits':['Small-sample extrapolation, not measured million-trajectory runtime.','Throughput depends on assigned CPU nodes, concurrency and filesystem contention.','Node-local scratch avoids repeated network filesystem writes.','Increasing trajectories reduces sampling error, not timestep error or classical-nuclear approximation.']}
    save(run/'runtime_estimate.json',result);save(ROOT/'result/runtime_estimate.json',result);print(json.dumps(result,indent=2))


def status(run):
    run=run.resolve();assert ROOT/'result' in run.parents
    m=json.loads((run/'production_manifest.json').read_text());states={};validated=0;reported=0
    for p in (run/'fc/batches').glob('batch_*/run_metadata.json'):
        r=json.loads(p.read_text());s=r['status'];states[s]=states.get(s,0)+1
        if s=='validated':validated+=r['n_trajectories']
        elif (p.parent/'progress.json').is_file():
            z=json.loads((p.parent/'progress.json').read_text());reported+=z.get('latest_reported_trajectory',0)
    result={'status':m['status'],'target_trajectories':1000000,'validated_trajectories':validated,'unvalidated_reported_iaver_sum':reported,'batch_states':states,'progress_note':'Only validated_trajectories is a checked completion count.'}
    save(run/'progress.json',result);print(json.dumps(result,indent=2))

def finalize(run):
    run=run.resolve();assert ROOT/'result' in run.parents
    mf=run/'production_manifest.json';manifest=json.loads(mf.read_text());model=manifest['model_manifest']
    missing=[]
    for i in range(1000):
        p=run/'fc/batches'/f'batch_{i:04d}'/'run_metadata.json'
        if not p.is_file() or json.loads(p.read_text()).get('status')!='validated':missing.append(i)
    if missing:
        manifest.update(status='incomplete',missing_or_failed_batches=missing);save(mf,manifest)
        raise RuntimeError(f'{len(missing)} batches missing or failed; not labeling as 1e6 trajectories')
    keys=['e_occupations','psit','msd','mean_trajectory_ipr','mean_TE'];seed_pairs=set()
    mean={};M2={};seen=set();qsum=qss=vsum=vss=0.;center_qsum=center_qss=0.;samples=0;energy_max=0.;prefix={};wall=[];qsum_m=np.zeros(M);qss_m=np.zeros(M);vsum_m=np.zeros(M);vss_m=np.zeros(M);samples_m=0
    for k in range(1000):
        p=run/'fc/batches'/f'batch_{k:04d}';meta=json.loads((p/'run_metadata.json').read_text());val=json.loads((p/'validation.json').read_text())
        assert meta['n_trajectories']==val['n_trajectories']==1000 and val['status']=='passed'
        assert meta['spade_binary_sha256']==model['spade_binary_sha256']
        pair=tuple(meta['seed_words']);assert pair not in seed_pairs;seed_pairs.add(pair)
        for name,h in model['input_sha256']['fc/production'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h
        with np.load(p/'spade_populations.npz',allow_pickle=False) as d:
            assert int(d['n_trajectories'])==1000 and int(d['nrow'])==int(d['ncol'])==15
            assert np.allclose(d['time_series'],np.arange(501)*.02,rtol=0,atol=1e-7)
            for h in d['initial_phase_sha256']:
                h=bytes(h)
                if h in seen:raise ValueError(f'Duplicate initial phase space in {p}')
                seen.add(h)
            for key in keys:
                a=d[key]
                assert np.isfinite(a).all()
                if k==0:mean[key]=a.copy();M2[key]=np.zeros_like(a)
                else:
                    delta=a-mean[key];mean[key]+=delta/(k+1);M2[key]+=delta*(a-mean[key])
            q=d['initial_q'];v=d['initial_v'];assert q.shape==v.shape==(1000,M*S)
            qsum+=float(q.sum());qss+=float((q*q).sum());vsum+=float(v.sum());vss+=float((v*v).sum());samples+=q.size
            center_qsum+=float(q[:,M*CENTER].sum());center_qss+=float((q[:,M*CENTER]**2).sum())
            for mode in range(M):
                qsum_m[mode]+=q[:,mode::M].sum();qss_m[mode]+=(q[:,mode::M]**2).sum();vsum_m[mode]+=v[:,mode::M].sum();vss_m[mode]+=(v[:,mode::M]**2).sum()
            samples_m+=q[:,::M].size
        energy_max=max(energy_max,val['max_sampled_energy_drift']);wall.append(meta['spade_wall_seconds'])
        if k+1 in [10,100,1000]:prefix[(k+1)*1000]={key:mean[key].copy() for key in ['e_occupations','msd']}
    assert len(seen)==1000000
    stderr={key:np.sqrt(np.maximum(M2[key],0)/(1000*999)) for key in keys}
    total=1000000;times=np.arange(501)*.02;p=mean['e_occupations'];msd=p@R2
    assert np.max(abs(p.sum(axis=1)-1))<1e-6 and np.max(abs(msd-mean['msd']))<1e-9
    assert abs(qsum/samples)<.001 and abs(vsum/samples)<.001
    qvar=qss/samples-(qsum/samples)**2;vvar=vss/samples-(vsum/samples)**2
    assert np.isclose(qvar,np.mean([1/(2*w) for w in MODEL['mode_frequencies']]),rtol=.02) and np.isclose(vvar,np.mean([w/2 for w in MODEL['mode_frequencies']]),rtol=.02)
    qvar_m=qss_m/samples_m-(qsum_m/samples_m)**2;vvar_m=vss_m/samples_m-(vsum_m/samples_m)**2
    assert np.allclose(qvar_m,[1/(2*w) for w in MODEL['mode_frequencies']],rtol=.02,atol=0) and np.allclose(vvar_m,[w/2 for w in MODEL['mode_frequencies']],rtol=.02,atol=0)
    center_sem=math.sqrt((center_qss-center_qsum**2/total)/(total*(total-1)))
    assert abs(center_qsum/total)<6*center_sem
    out=run/'fc/combined';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'spade_populations.npz',time_series=times,e_occupations=p,e_occupations_stderr=stderr['e_occupations'],psit=mean['psit'],msd=msd,msd_stderr=stderr['msd'],rmsd=np.sqrt(msd),mean_trajectory_ipr=mean['mean_trajectory_ipr'],mean_TE=mean['mean_TE'],n_trajectories=total,nrow=N,ncol=N,mode='fc',mode_couplings=np.asarray(model["model"]["mode_couplings"]),mode_frequencies=np.asarray(model["model"]["mode_frequencies"]),J=1.,reference_nu_max_requested=MODEL['nu_max'],spade_quantum_phonon_cutoff_supported=False,stderr_estimator='1000 independent batch means, each averaging 1000 trajectories')
    with (out/'observables.csv').open('w') as h:
        w=csv.writer(h);w.writerow(['time_au','center_population','center_stderr_batch_means','MSD','MSD_stderr_batch_means','RMSD','mean_trajectory_IPR','mean_TE'])
        w.writerows(zip(times,p[:,CENTER],stderr['e_occupations'][:,CENTER],msd,stderr['msd'],np.sqrt(msd),mean['mean_trajectory_ipr'],mean['mean_TE']))
    convergence=[]
    for count,d in prefix.items():
        convergence.append({'trajectories':count,'final_RMSD':float(np.sqrt(d['msd'][-1])),'final_center_population':float(d['e_occupations'][-1,CENTER]),'max_population_absolute_difference_from_full':float(np.max(abs(d['e_occupations']-p))),'max_RMSD_absolute_difference_from_full':float(np.max(abs(np.sqrt(d['msd'])-np.sqrt(msd))))})
    save(out/'trajectory_convergence.json',convergence)
    result={'status':'complete','n_trajectories':total,'validated_batches':1000,'unique_batch_seed_pairs':len(seed_pairs),'unique_initial_phase_space_points':len(seen),'nrow':N,'ncol':N,'mode':'fc','initial_q_mean':qsum/samples,'initial_q_variance':qvar,'initial_v_mean':vsum/samples,'initial_v_variance':vvar,'initial_q_variance_by_mode':qvar_m.tolist(),'initial_v_variance_by_mode':vvar_m.tolist(),'initial_center_q_mean':center_qsum/total,'initial_center_q_sem':center_sem,'final_center_population':float(p[-1,CENTER]),'final_center_stderr':float(stderr['e_occupations'][-1,CENTER]),'final_MSD':float(msd[-1]),'final_MSD_stderr':float(stderr['msd'][-1]),'final_RMSD':float(np.sqrt(msd[-1])),'max_population_sum_error':float(np.max(abs(p.sum(axis=1)-1))),'sampled_energy_trajectories':10000,'max_sampled_energy_drift':energy_max,'batch_wall_seconds_median':float(np.median(wall)),'stderr_estimator':'1000 independent batch means, each averaging 1000 trajectories; not exact within-trajectory pooled variance','time_step_convergence_established':False,'spade_quantum_phonon_cutoff_supported':False}
    save(out/'summary.json',result)
    manifest.update(status='complete',results=result,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat());save(mf,manifest)
    (out/'RESULTS.md').write_text('# 15×15 Holstein 2-mode lambda4 S4 FC: SPADE\n\n1,000,000 条轨迹完成，1000 批全部验证，初始相空间点无重复。\n\n'+f't=10 RMSD={np.sqrt(msd[-1]):.9g}；MSD={msd[-1]:.9g} ± {stderr["msd"][-1]:.3g}。\n\n统计误差由 1000 个独立等样本量批次均值估计。尚未验证时间步长收敛；经典核演化不实施 nu_max 量子截断。\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['audit','batch','estimate','finalize','status']);p.add_argument('path',nargs='?');p.add_argument('--output');a=p.parse_args()
    if a.command=='audit':audit()
    elif a.command=='batch':batch(a.path,a.output)
    elif a.command=='estimate':estimate(a.path)
    elif a.command=='finalize':finalize(Path(a.path))
    elif a.command=='status':status(Path(a.path))
