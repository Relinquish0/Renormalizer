"""Common benchmark-only SVD and residual-controlled Lanczos policy.

The regular Python Multiset API and its default QR/Krylov implementation remain
unchanged. This adapter is scoped to the matched three-way experiment process.
"""
import ctypes as ct
from pathlib import Path
import functools
import numpy as np

CAP=24

def library(root):
    lib=ct.CDLL(str(Path(root)/'libmatched.so'))
    ptr=ct.c_void_p
    lib.matched_project.argtypes=[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ptr,ptr,ptr]
    lib.matched_node.argtypes=[ct.c_int]
    lib.matched_open.argtypes=[ct.c_char_p]
    return lib

def install(lib):
    from renormalizer.mps.backend import xp
    from renormalizer.mps.matrix import asnumpy
    from renormalizer.tn import multiset_time_evolution as ev
    from renormalizer.tn.multiset_ttn import MsTTNS

    def lanczos(action,dt,initial,**unused):
        x=xp.asarray(initial).ravel(); norm=float(xp.linalg.norm(x))
        if not np.isfinite(norm) or norm<=0 or dt.real!=0: raise ValueError('invalid local propagation')
        a=np.zeros(CAP);b=np.zeros(CAP);y=np.empty(CAP,complex);q=[x/norm]
        for j in range(min(CAP,x.size)):
            w=xp.asarray(action(q[j])).ravel();a[j]=xp.vdot(q[j],w).real.item()
            w=w-a[j]*q[j]
            if j:w-=b[j-1]*q[j-1]
            b[j]=float(xp.linalg.norm(w))
            result=lib.matched_project(j+1,x.size,dt.imag,norm,1e-10,a.ctypes.data,b.ctypes.data,y.ctypes.data)
            if result<0:raise ArithmeticError('matched Lanczos failed %d'%result)
            if result==1:
                out=y[0]*q[0]
                for k in range(1,j+1):out+=y[k]*q[k]
                return out,j+1
            q.append(w/b[j])
        raise ArithmeticError('unreachable Lanczos limit')

    def split(self,mat,left,right,system):
        if system!='L' or np.any(left) or np.any(right):raise NotImplementedError('matched zero-QN SVD only')
        # Explicit 2D gesvd calls retain the previous SVD algorithm. CuPy's 3D
        # stacked svd can choose a different driver for these large matrices.
        us,vs=[],[]
        for source in xp.asarray(mat):
            u,s,vh=xp.linalg.svd(source,full_matrices=False)
            us.append(asnumpy(u));vs.append(asnumpy((s[:,None]*vh).T))
        qn=np.zeros((us[0].shape[-1],1),int)
        return np.stack(us),qn,np.stack(vs),qn

    def tag(func,bond):
        @functools.wraps(func)
        def call(*args):
            node,state=args[1:3] if bond else args[:2]
            lib.matched_node(state.node_idx[node]);return func(*args)
        return call

    def backward(state,operator,env,coeff,tau):
        degrees=[]
        def visit(node):
            value,m=ev.evolve_1site(node,state,operator,env,coeff,tau)
            state.set_node_tensor_batch(node,value.reshape((state.nset,)+node.shape));degrees.append(m)
            for axis in reversed(range(len(node.children))):
                child=node.children[axis];r=state.decompose_to_child(node,axis)
                env.build_parent_environ_node(node,axis,state,operator)
                value,m=ev.evolve_0site(r,child,state,operator,env,coeff,-tau)
                state.merge_to_child(node,axis,value.reshape(r.shape));degrees.append(m)
                visit(child);state.push_cano_to_parent(child);env.build_children_environ_node(child,state,operator)
        visit(state.root);return degrees

    MsTTNS._batched_qr_qn=split
    ev.expm_krylov=lanczos;ev.evolve_0site=tag(ev.evolve_0site,True);ev.evolve_1site=tag(ev.evolve_1site,False)
    ev._tdvp_ps_backward=backward
