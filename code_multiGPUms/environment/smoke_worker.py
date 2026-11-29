"""Execute small numerical checks in a disposable reproduction workspace."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys


def module(path):
    spec = importlib.util.spec_from_file_location('smoke_input', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('mode')
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();code=a.root/a.case/'code';a.output.mkdir(parents=True,exist_ok=True)
    os.environ.update(OUTPUT_DIR=str(a.output),RENO_NO_GPU='1',RENO_LOG_LEVEL='30',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1')
    # Keep CPU validation independent of whether a GPU happens to be visible.
    sys.modules['cupy']=None
    import numpy as np
    if a.mode=='native-spade':
        import resource
        _, hard = resource.getrlimit(resource.RLIMIT_STACK)
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
        source=code/'surface_hopping'
        inputs=module(source/('run_spade.py' if a.case=='29x29_1mode' else 'prepare_inputs.py')).INPUTS
        for name in ['HAM','COORD','CTRL']:
            text=inputs.get(name,inputs.get('fc/production/'+name))
            assert text is not None
            if name=='CTRL':
                for key,value in [('naver',1),('nstep',2),('nsnap',2),('naver_step',1)]:
                    text=re.sub(r'(?m)^'+key+r'\s*=\s*[^\n]+',key+' = '+str(value),text)
                text=re.sub(r'n_traj=\d+','n_traj=1',text)
            (a.output/name).write_text(text)
        binary=os.environ['SPADE_BINARY']
        command=[binary]
        env=dict(os.environ,SPADE_RNG_SEED_1='1729',SPADE_RNG_SEED_2='20261127',
            SPADE_SEED_IDENTITY='reproduction-smoke',
            SPADE_BINARY_SHA256='af537a0cab60d2933569d01d35e60bec72a4465f19ff215a84ec58eac1ac0cad')
        hook=source/'seed_rng.gdb'
        if not hook.exists():hook=a.root/'environment/seed_rng.gdb'
        if hook.exists():
            command=['gdb','-nx','--batch','--return-child-result','-x',str(hook),'--args',binary]
        with (a.output/'solver.log').open('w') as stream:
            subprocess.run(command,cwd=a.output,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        assert '-----  END  -----' in (a.output/'solver.log').read_text()
        values=np.loadtxt(a.output/'csit_aver.out',skiprows=4,ndmin=2)
        assert values.shape==(3,842 if a.case=='29x29_1mode' else 226)
        np.testing.assert_allclose(values[:,1:].sum(1),1,rtol=0,atol=1e-6)
        assert np.isfinite(values).all()
        if hook.exists():
            assert json.loads((a.output/'rng_seed.json').read_text())['seed_words']==[1729,20261127]
    elif a.case=='21x21_multiGPU_scaling':
        sys.path[:0]=[str(code/'source'),str(code)]
        from scipy.linalg import expm
        import mpi_krylov_patch as krylov
        from detailed_timing import DetailedTimer
        krylov.install_patch()
        rng=np.random.default_rng(178);matrix=rng.normal(size=(24,24));matrix=(matrix+matrix.T)/2
        vector=rng.normal(size=24).astype(complex)
        got,_=krylov.expm_krylov_sync(lambda value:matrix@value,-.1j,vector,block_size=24)
        np.testing.assert_allclose(got,expm(-.1j*matrix)@vector,rtol=0,atol=1e-8)
        timer=DetailedTimer(str(a.output/'timing.json'));timer.start_evolution()
        assert timer.measure('check',sum,[1,2,3])==6
        timer.finish_step(1);timer.dump(status='ok')
    else:
        if a.case=='Memory_Scaling':
            entry=code/'validate_serial.py'
        elif a.case.startswith('15x15_'):
            entry=code/'multiset_chi24/validate.py';os.environ['VALIDATE_COLS']='2'
        elif a.case=='11x11_accuracy_efficiency':
            entry=code/'serial/run_holstein1111.py'
            os.environ.update(NROW='2',NCOL='2',NU_MAX='2',MAX_BONDDIM='8',N_STEPS='2',IF_STARTUP_SUBSTEPS='0')
        elif a.case=='29x29_1mode':
            entry=code/'multiset/run_dynamics.py'
            os.environ.update(NROW='2',NCOL='2',NU_MAX='2',MAX_BONDDIM='2',NSTEPS='2',EVOLVE_DT='.01',SAVE_FINAL_MPS='0')
        elif a.case=='pbi_spectra':
            entry=code/(a.mode+'.py')
            os.environ.update(MAX_BONDDIM='8',NSTEPS='1',INSTEPS='1',EVOLVE_DT='.1')
        elif a.case=='p3ht_ttns':
            entry=code/'multiset_ttns/run_dynamics_ttn.py'
            os.environ.update(MAX_BONDDIM='4',DT_FS='.001',TOTAL_FS='.001',
                P3HT_PRIMITIVE_BASIS='singleset_nb18',P3HT_TREE_TOPOLOGY='treex',TREE_X_TOPOLOGY='singleset_reference',
                RENO_MS_KRYLOV_BLOCK='24',RENO_MS_EXPANSION_MODE='one_hop',RENO_MS_GRAPH_HINT_MAXDIM='2',
                STARTUP_SUBSTEPS_N='1',IF_RDM='0',IF_BOND_ENTROPY='0')
        else:raise ValueError(a.case)
        sys.path[:0]=[str(entry.parent/'source'),str(entry.parent/'runtime'),str(entry.parent)]
        sys.argv=[str(entry)]+([a.mode] if a.case=='11x11_accuracy_efficiency' else [])
        runpy.run_path(str(entry),run_name='__main__')
        if a.case=='pbi_spectra':
            files=list(a.output.glob('*.npz'));assert files
            for path in files:
                with np.load(path,allow_pickle=False) as z:
                    if 'autocorr' in z.files:
                        assert len(z['autocorr'])==2 and np.isfinite(z['autocorr']).all()
    print('SMOKE PASSED:',a.case,a.mode)


if __name__=='__main__':main()
