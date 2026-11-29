#!/usr/bin/env python3
"""Run the installed SPADE binary on node-local scratch; preserve validated outputs."""
import sys
import argparse, datetime, hashlib, json, os, re, shutil, socket, subprocess, tarfile, tempfile, time
from pathlib import Path
ROOT=Path(os.environ.get('SPADE_CASE_ROOT',str(Path(__file__).resolve().parents[2]))).resolve()
CODE=Path(__file__).resolve().parent
PYTHON=sys.executable

def save(p,d):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['smoke','production']);parser.add_argument('--run',required=True);parser.add_argument('--batch',type=int,default=0);parser.add_argument('--threads',type=int,default=1)
    a=parser.parse_args();run=Path(a.run).resolve()
    assert ROOT/'result' in run.parents
    if a.stage=='smoke':
        dest=run/f'threads_{a.threads}';input_dir=CODE/'inputs/fc/smoke';manifest=ROOT/'result/model_manifest.json'
    else:
        dest=run/'fc/batches'/f'batch_{a.batch:04d}';input_dir=run/'inputs/fc';manifest=run/'model_manifest.json'
    if (dest/'run_metadata.json').exists():
        previous=json.loads((dest/'run_metadata.json').read_text())
        if previous.get('status')=='validated' and (dest/'spade_populations.npz').is_file():
            print('Validated batch already exists:',dest,flush=True);return
        dest.rename(dest.with_name(dest.name+'_failed_'+str(time.time_ns())))
    dest.mkdir(parents=True,exist_ok=False)
    model=json.loads(manifest.read_text())
    binary=Path(model['spade_binary']);assert hashlib.sha256(binary.read_bytes()).hexdigest()==model['spade_binary_sha256']
    expected=model['input_sha256']['fc/'+a.stage]
    for f,h in expected.items():assert hashlib.sha256((input_dir/f).read_bytes()).hexdigest()==h
    scratch=Path(tempfile.mkdtemp(prefix=f'spade15_2mode_{os.getenv("SLURM_JOB_ID","local")}_{a.batch}_',dir='/tmp'))
    meta={'status':'running','stage':a.stage,'mode':'fc','batch':a.batch,'threads':a.threads,'node':socket.gethostname(),'job_id':os.getenv('SLURM_JOB_ID'),'array_job_id':os.getenv('SLURM_ARRAY_JOB_ID'),'scratch_path':str(scratch),'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'spade_binary':str(binary),'spade_binary_sha256':model['spade_binary_sha256'],'model_manifest_path':str(manifest)}
    save(dest/'run_metadata.json',meta)
    try:
        for f in expected:shutil.copy2(input_dir/f,scratch/f)
        env=os.environ.copy();env.update(OMP_NUM_THREADS=str(a.threads),MKL_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1',MKL_DYNAMIC='FALSE',OMP_DYNAMIC='FALSE',OMP_PLACES='cores',OMP_PROC_BIND='spread',TMPDIR=str(scratch),PYTHONDONTWRITEBYTECODE='1')
        (scratch/'modules.txt').write_text('Environment inherited from the submitting shell.\n')
        with (scratch/'dynamic_libraries.txt').open('w') as out:subprocess.run(['ldd',str(binary)],stdout=out,env=env,check=True)
        # Explicitly seed the installed binary, avoiding its millisecond-only default.
        if a.stage=='production':
            master=json.loads((run/'production_manifest.json').read_text())['rng_master_seed']
            identity=f'{master}/batch/{a.batch}'
        else:
            identity=f'{run.name}/reproducible-thread-comparison'
        digest=hashlib.sha256(identity.encode()).digest()
        seeds=[int.from_bytes(digest[i:i+8],'little')%2147483000+1 for i in (0,8)]
        env.update(SPADE_RNG_SEED_1=str(seeds[0]),SPADE_RNG_SEED_2=str(seeds[1]),SPADE_SEED_IDENTITY=identity,SPADE_BINARY_SHA256=model['spade_binary_sha256'])
        meta.update(seed_words=seeds,seed_identity=identity)
        save(dest/'run_metadata.json',meta)
        start=time.monotonic()
        with (scratch/'spade.log').open('w') as out:
            proc=subprocess.Popen([shutil.which('time') or '/usr/bin/time','-v','-o',str(scratch/'resource_usage.txt'),'gdb','-nx','--batch','--return-child-result','-x',str(CODE/'seed_rng.gdb'),'--args',str(binary)],cwd=scratch,stdout=out,stderr=subprocess.STDOUT,env=env)
            while proc.poll() is None:
                time.sleep(5)
                if time.monotonic()-start > 30:
                    text=(scratch/'spade.log').read_text(errors='replace')
                    done=re.findall(r'iaver\s*=\s*(\d+)',text)
                    save(dest/'progress.json',{'status':'running','elapsed_seconds':time.monotonic()-start,'latest_reported_trajectory':int(done[-1]) if done else 0,'requested_trajectories':8 if a.stage=='smoke' else 1000,'note':'iaver is SPADE progress, not a validated completion count'})
                    shutil.copy2(scratch/'spade.log',dest/'spade.log')
        meta.update(spade_wall_seconds=time.monotonic()-start,exit_code=proc.returncode)
        if proc.returncode:raise RuntimeError(f'SPADE exit status {proc.returncode}')
        text=(scratch/'spade.log').read_text()
        assert '-----  END  -----' in text and 'Input error' not in text
        assert json.loads((scratch/'rng_seed.json').read_text())['seed_words']==seeds
        save(scratch/'run_metadata.json',meta)
        # Reduce all computed trajectories into batch means; Python never propagates dynamics.
        subprocess.run([PYTHON,'-B',str(CODE/'analyze.py'),'batch',str(scratch),'--output',str(dest)],check=True,env={**env,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        for name in ['spade.log','resource_usage.txt','modules.txt','dynamic_libraries.txt','HAM','COORD','CTRL','rng_seed.json']:
            shutil.copy2(scratch/name,dest/name)
        archive=dest/'raw_outputs.tar.gz.tmp'
        with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
            for f in sorted(scratch.iterdir()):
                if f.is_file():tar.add(f,arcname=f.name)
        archive.replace(dest/'raw_outputs.tar.gz')
        meta.update(status='validated',n_trajectories=8 if a.stage=='smoke' else 1000,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),raw_archive_sha256=hashlib.sha256((dest/'raw_outputs.tar.gz').read_bytes()).hexdigest(),stored_bytes=sum(p.stat().st_size for p in dest.iterdir() if p.is_file()))
        save(dest/'run_metadata.json',meta);save(dest/'progress.json',{'status':'validated','completed_trajectories':meta['n_trajectories']})
        shutil.rmtree(scratch)
        print(json.dumps(meta,indent=2),flush=True)
    except BaseException as exc:
        meta.update(status='failed',error=repr(exc));save(dest/'run_metadata.json',meta)
        # Keep the node-local files and a shared-filesystem failure archive for diagnosis.
        with tarfile.open(dest/'failed_raw_outputs.tar.gz','w:gz',compresslevel=3) as tar:
            for f in scratch.iterdir():
                if f.is_file():tar.add(f,arcname=f.name)
        raise
if __name__=='__main__':main()
