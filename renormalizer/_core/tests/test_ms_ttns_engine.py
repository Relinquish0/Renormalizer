"""Coupled Multiset sweep against an independent dense global exponential."""
import numpy as np
import pytest
from scipy.linalg import expm
from renormalizer._core.ms_ttns import NativeMsTtns,available

pytestmark=pytest.mark.skipif(not available(),reason='resident Multiset engine not built')


@pytest.mark.parametrize('device',[-1,0])
@pytest.mark.parametrize('optimized',[False,True])
@pytest.mark.parametrize('identity_only',[False,True])
@pytest.mark.parametrize('policy',['python-ms-svd-v2','matched-ms-svd-v1'])
def test_coupled_complex_dense_and_ownership(device,optimized,identity_only,policy):
    from renormalizer import BasisSHO,Op
    from renormalizer.tn import BasisTree,TTNS,MsTTNS,MsTTNO
    from renormalizer.utils import EvolveConfig,EvolveMethod
    bases=[BasisSHO(0,1,2),BasisSHO(1,1,2)]
    tree=BasisTree.binary(bases)
    components=[TTNS.random(tree,0,2).to_complex() for _ in range(2)]
    components[0].root.tensor*=np.sqrt(.6)
    components[1].root.tensor*=np.sqrt(.4)*np.exp(.3j)
    state=MsTTNS.from_ttns_list(components)
    state.evolve_config=EvolveConfig(EvolveMethod.tdvp_ps,adaptive=False)
    h0=[Op(r'b^\dagger b',0,.7),Op(r'b^\dagger + b',1,.4)]
    h1=[Op(r'b^\dagger b',1,.2),Op(r'b^\dagger + b',0,.1)]
    coupling=0 if identity_only else .04
    v=[Op('I',0,.11)]+([] if identity_only else [Op('b',0,coupling)])
    vh=[Op('I',0,.11)]+([] if identity_only else [Op(r'b^\dagger',0,coupling)])
    operator=MsTTNO(tree,[[h0,v],[vh,h1]],nset=2)
    n=np.diag([0.,1.]); b=np.array([[0.,1.],[0.,0.]]);x=b+b.T;eye=np.eye(2)
    dv=.11*np.eye(4)+coupling*np.kron(b,eye)
    h=np.block([[.7*np.kron(n,eye)+.4*np.kron(eye,x),dv],
                [dv.conj().T,.2*np.kron(eye,n)+.1*np.kron(x,eye)]])
    vector=lambda s:np.concatenate([c.todense(order=bases).ravel() for c in s.ttns_list])
    initial=vector(state)
    native=NativeMsTtns.from_python(state,operator,device,policy=policy,
                                   reuse_workspace=optimized,strided_gemm=optimized,simplify_identity=optimized,batch_pairs=optimized,
                                   svd_workers=4 if optimized else 1)
    assert native.identity_pairs==(2 if optimized and identity_only else 0)
    np.testing.assert_allclose(native.populations(),[.6,.4],atol=1e-12)
    native.step(.02)
    snapshot=native.to_python();old=vector(snapshot).copy()
    np.testing.assert_allclose(old,expm(-.02j*h)@initial,atol=1e-10,rtol=1e-9)
    expected=[np.vdot(old[i*4:(i+1)*4],old[i*4:(i+1)*4]).real for i in range(2)]
    np.testing.assert_allclose(native.populations(),expected,atol=1e-11)
    native.step(.02);native.step(.02)
    np.testing.assert_allclose(vector(native.to_python()),expm(-.06j*h)@initial,atol=1e-10,rtol=1e-9)
    np.testing.assert_array_equal(vector(snapshot),old)
    np.testing.assert_array_equal(vector(state),initial)
    with pytest.raises(ValueError):native.step(float('nan'))
    np.testing.assert_allclose(vector(native.to_python()),expm(-.06j*h)@initial,atol=1e-10,rtol=1e-9)
    assert len(native.trace)==3*2*(2*len(tree.node_list)-1)
