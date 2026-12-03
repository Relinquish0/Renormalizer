"""Single-site projector-splitting sweep with temporary device-resident tensors."""
import os
from renormalizer.mps.backend import USE_GPU, xp as cp
from scipy import stats
from renormalizer.lib import expm_krylov
from renormalizer._core.gpu_qn import GPUQNContext
from renormalizer.mps.lib import Environ
from renormalizer.mps.hop_expr import hop_expr


class _DeviceView:
    def __init__(self,tensors): self.tensors=tensors
    def __len__(self): return len(self.tensors)
    def __getitem__(self,i): return self.tensors[i]
    def __setitem__(self,i,value): self.tensors[i]=value
    def conj(self): return _DeviceView([x.conj() for x in self.tensors])


def evolve_ps_resident(mps,mpo,dt):
    if not USE_GPU: raise RuntimeError('resident sweep requires an active CuPy backend')
    threshold=os.environ.get('RENO_GPU_QN_MIN_ELEMENTS')
    ctx=GPUQNContext(os.environ.get('RENO_GPU_QN','host'),None if threshold is None else int(threshold))
    state=_DeviceView([ctx.upload(x.array) for x in mps])
    operator=_DeviceView([ctx.upload(x.array) for x in mpo])
    environ=Environ(state,operator,storage='device')
    local_steps=[]
    for _ in range(2):
        for i in mps.iter_idx_list(full=True):
            system='L' if mps.to_right else 'R'
            left=environ.read('L',i-1); right=environ.read('R',i+1)
            shape=list(state[i].shape)
            hop=hop_expr(left,right,[operator[i]],shape)
            evolved,j=expm_krylov(lambda y:hop(y.reshape(shape)).ravel(),-1j*dt/2,state[i].ravel())
            local_steps.append(j); evolved=evolved.reshape(shape)
            ql,qr,_=mps._get_big_qn([i])
            u,new_ql,v,new_qr=ctx.decompose(evolved,ql,qr,mps.qntot,QR=True,system=system)
            vt=v.T
            if not mps.to_right and i!=0:
                state[i]=vt.reshape([-1]+shape[1:]); mps.qn[i]=new_qr; mps.qnidx=i-1
                right=environ.GetLR('R',i,state,operator,itensor=right,method='System')
                shape_u=u.shape; hop_u=hop_expr(left,right,[],shape_u)
                bond,j=expm_krylov(lambda y:hop_u(y.reshape(shape_u)).ravel(),1j*dt/2,u.ravel())
                local_steps.append(j)
                state[i-1]=cp.tensordot(state[i-1],bond.reshape(shape_u),axes=(-1,0))
            elif mps.to_right and i!=len(mps)-1:
                state[i]=u.reshape(shape[:-1]+[-1]); mps.qn[i+1]=new_ql; mps.qnidx=i+1
                left=environ.GetLR('L',i,state,operator,itensor=left,method='System')
                shape_v=vt.shape; hop_v=hop_expr(left,right,[],shape_v)
                bond,j=expm_krylov(lambda y:hop_v(y.reshape(shape_v)).ravel(),1j*dt/2,vt.ravel())
                local_steps.append(j)
                state[i+1]=cp.tensordot(bond.reshape(shape_v),state[i+1],axes=(1,0))
            else: state[i]=evolved
        mps._switch_direction()
    for i,tensor in enumerate(state.tensors): mps[i]=ctx.download(tensor)
    mps.evolve_config.stat=stats.describe(local_steps)
    mps.evolve_config.gpu_stats=dict(ctx.stats,local_steps=local_steps,
        persistent_tensor_bytes=sum(x.nbytes for x in state.tensors)+sum(x.nbytes for x in operator.tensors),
        environment_bytes=sum(x.nbytes for x in environ._virtual_disk.values()))
    return mps
