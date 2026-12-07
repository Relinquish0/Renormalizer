"""Full set-sharded sweep: dense physics, global convergence, and ownership."""
import renormalizer
import numpy as np
import pytest
from scipy.linalg import expm
from renormalizer._core.engine import require,available
from renormalizer._core.ms_ttns import NativeMsTtns

pytestmark=pytest.mark.skipif(not available(),reason='native engine not built')

def require_four():
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount()<4:pytest.skip('requires four allocated GPUs')
    assert hasattr(require(),'ShardedTtnsEngine')

@pytest.mark.parametrize('batch',[False,True])
def test_full_four_set_sweep(batch):
    require_four()
    from renormalizer import BasisSHO,Op
    from renormalizer.tn import BasisTree,TTNS,MsTTNS,MsTTNO
    from renormalizer.utils import EvolveConfig,EvolveMethod
    bases=[BasisSHO(i,1.,2) for i in range(4)];tree=BasisTree.binary(bases)
    components=[TTNS.random(tree,0,4).to_complex() for _ in range(4)]
    for i,c in enumerate(components):c.root.tensor*=np.sqrt((i+1)/10)*np.exp(.3j*i)
    state=MsTTNS.from_ttns_list(components);state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
    terms=[[None]*4 for _ in range(4)]
    eye=np.eye(2);number=np.diag([0.,1.]);b=np.array([[0.,1.],[0.,0.]])
    def kron(parts):
        value=np.ones((1,1))
        for p in parts:value=np.kron(value,p)
        return value
    blocks=[[np.zeros((16,16),complex) for _ in range(4)] for _ in range(4)]
    for i in range(4):
        terms[i][i]=[Op(r'b^\dagger b',j,.1*(i+j+1)) for j in range(4)]
        blocks[i][i]=sum(.1*(i+j+1)*kron([number if k==j else eye for k in range(4)]) for j in range(4))
        if i<3:
            terms[i][i+1]=[Op('I',0,.07),Op('b',i,.03)]
            terms[i+1][i]=[Op('I',0,.07),Op(r'b^\dagger',i,.03)]
            blocks[i][i+1]=.07*np.eye(16)+.03*kron([b if k==i else eye for k in range(4)])
            blocks[i+1][i]=blocks[i][i+1].conj().T
    op=MsTTNO(tree,terms,nset=4)
    vector=lambda s:np.concatenate([c.todense(order=bases).ravel() for c in s.ttns_list])
    x=vector(state);h=np.block(blocks)
    one=NativeMsTtns.from_python(state,op,device=0,batch_pairs=batch)
    four=NativeMsTtns.from_python(state,op,devices=[0,1,2,3],batch_pairs=batch)
    saved=None
    for step in range(1,4):
        one.step(.02);four.step(.02)
        actual=vector(four.to_python())
        np.testing.assert_allclose(vector(one.to_python()),expm(-.02j*step*h)@x,rtol=2e-9,atol=2e-10)
        np.testing.assert_allclose(actual,expm(-.02j*step*h)@x,rtol=2e-9,atol=2e-10)
        np.testing.assert_allclose(actual,vector(one.to_python()),rtol=2e-9,atol=2e-10)
        expected=np.array([np.vdot(actual[i*16:(i+1)*16],actual[i*16:(i+1)*16]).real for i in range(4)])
        before=four.context.stats;np.testing.assert_allclose(four.populations(),expected,atol=1e-11)
        after=four.context.stats;assert after['d2h_bytes']-before['d2h_bytes']==32
        if step==1:saved=four.to_python();first=vector(saved).copy()
    np.testing.assert_array_equal(vector(saved),first);np.testing.assert_array_equal(vector(state),x)
    with pytest.raises(ValueError):four.step(float('nan'))
    np.testing.assert_allclose(vector(four.to_python()),actual,atol=1e-13)
    assert four.context.stats['peer_bytes']>0
    assert all(c.stats['peak_live_bytes']>0 for c in four.contexts)
    for inode in range(four.nn):
        for a,tensor in enumerate(four.state.export_sites()[inode*4:(inode+1)*4]):assert tensor.device==a
    np.testing.assert_array_equal(four.trace[:,[0,1,3]],one.trace[:,[0,1,3]])

def test_global_krylov_crosses_24():
    require_four();core=require();contexts=[core.Context(d) for d in range(4)]
    rng=np.random.RandomState(592);n=64;per=16
    h=np.diag(np.linspace(-30.,30.,n)).astype(complex)
    noise=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));h+=(noise+noise.conj().T)/30
    x=rng.normal(size=n)+1j*rng.normal(size=n)
    initial=[core.Tensor.from_numpy(x[i*per:(i+1)*per],contexts[i]) for i in range(4)]
    owners=list(range(4));terms=[]
    for a in range(4):
        for b in range(4):
            idx=len(initial);initial.append(core.Tensor.from_numpy(h[a*per:(a+1)*per,b*per:(b+1)*per],contexts[a]));owners.append(a)
            terms.append(dict(target=a,source=b,inputs=[idx,b],plan=[(0,1,[1],[0],[0])]))
    program=[dict(kind='coupled',inputs=list(range(len(initial))),outputs=[0,1,2,3],terms=terms,node=0,sign=1)]
    engine=core.ShardedTtnsEngine(initial,4,len(initial),len(initial),program,contexts,[0,1,2,3],owners)
    engine.krylov_rtol=1e-10;engine.krylov_atol=1e-12;engine.krylov_block_size=2
    engine.step(2.)
    actual=np.concatenate([t.to_numpy() for t in engine.export_sites()])
    assert engine.trace[0][2]>24
    np.testing.assert_allclose(actual,expm(-1j*h)@x,rtol=2e-9,atol=2e-10)
    # A second solve tests reused remote generations / basis workspaces.
    engine.step(2.)
    np.testing.assert_allclose(np.concatenate([t.to_numpy() for t in engine.export_sites()]),expm(-2j*h)@x,rtol=3e-9,atol=3e-10)

def test_mid_sweep_rollback_and_retry():
    require_four();import cupy as cp
    core=require();contexts=[core.Context(d) for d in range(4)]
    rng=np.random.RandomState(593);h=rng.normal(size=(8,8));h=(h+h.T)/30
    x=(rng.normal(size=8)+1j*rng.normal(size=8));initial=[core.Tensor.from_numpy(x[i*2:i*2+2],contexts[i]) for i in range(4)]
    owners=list(range(4));program=[];repair=None
    for phase in range(2):
        terms=[]
        for a in range(4):
            for b in range(4):
                value=h[a*2:a*2+2,b*2:b*2+2].astype(complex).copy()
                if phase==1 and a==b==0:value[:]=np.nan;repair=len(initial)
                index=len(initial);initial.append(core.Tensor.from_numpy(value,contexts[a]));owners.append(a)
                terms.append(dict(target=a,source=b,inputs=[index,b],plan=[(0,1,[1],[0],[0])]))
        program.append(dict(kind='coupled',inputs=[0,1,2,3]+[t['inputs'][0] for t in terms],
                            outputs=[0,1,2,3],terms=terms,node=phase,sign=1))
    engine=core.ShardedTtnsEngine(initial,4,len(initial),len(initial),program,contexts,[0,1,2,3],owners)
    with pytest.raises(RuntimeError,match='node=1'):engine.step(.2)
    assert engine.steps==0 and len(engine.trace)==0
    np.testing.assert_array_equal(np.concatenate([v.to_numpy() for v in engine.export_sites()]),x)
    with cp.cuda.Device(0):
        cp.asarray(initial[repair])[:]=cp.asarray(h[:2,:2]);cp.cuda.runtime.deviceSynchronize()
    engine.step(.2)
    assert engine.steps==1 and len(engine.trace)==2
    np.testing.assert_allclose(np.concatenate([v.to_numpy() for v in engine.export_sites()]),expm(-.2j*h)@x,rtol=1e-9,atol=1e-10)
