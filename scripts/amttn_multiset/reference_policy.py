"""Shared SVD and traversal only; each reference retains its native expmv.

No replacement of renormalizer.lib.expm_krylov is permitted here. Wrappers
record completed local calls, without changing inputs or returned values.
"""
import functools
import numpy as np

def install():
    from renormalizer.mps.backend import xp
    from renormalizer.mps.matrix import asnumpy
    from renormalizer.tn import multiset_time_evolution as ev
    from renormalizer.tn.multiset_ttn import MsTTNS
    from renormalizer.lib import expm_krylov
    assert ev.expm_krylov is expm_krylov
    trace=[]
    def split(self,mat,left,right,system):
        if system!='L' or np.any(left) or np.any(right):raise NotImplementedError('zero-QN fixed SVD only')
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
            result=func(*args)
            trace.append((state.node_idx[node],int(result[0].size),int(result[1]),-1 if bond else 1))
            return result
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
    ev.evolve_0site=tag(ev.evolve_0site,True);ev.evolve_1site=tag(ev.evolve_1site,False)
    ev._tdvp_ps_backward=backward
    assert ev.expm_krylov is expm_krylov
    return trace
