"""Benchmark-only common singleset policy; no source checkout is patched."""
import functools
import numpy as np

def install(shared):
    from renormalizer.mps.backend import xp
    from renormalizer.mps.matrix import asnumpy
    from renormalizer.tn import tree, time_evolution as single


    def lanczos(action, dt, initial, **unused):
        x = xp.asarray(initial).reshape(-1)
        norm = float(xp.linalg.norm(x))
        if not np.isfinite(norm) or norm <= 0 or dt.real != 0:
            raise ValueError("Invalid local real-time propagation")
        a, b = np.empty(12), np.empty(12)
        y = np.empty(12, np.complex128)
        q = [x / norm]
        for j in range(min(12, x.size)):
            w = xp.asarray(action(q[j])).reshape(-1)
            a[j] = xp.vdot(q[j], w).real.item()
            w = w - a[j] * q[j]
            if j:
                w -= b[j-1] * q[j-1]
            b[j] = float(xp.linalg.norm(w))
            status = shared.matched_project(j+1, x.size, dt.imag, norm, 1e-10,
                                            a.ctypes.data, b.ctypes.data, y.ctypes.data)
            if status < 0:
                raise ArithmeticError(f"Local Lanczos failure {status}")
            if status == 1:
                out = y[0] * q[0]
                for k in range(1,j+1):
                    out += y[k] * q[k]
                return out, j+1
            q.append(w / b[j])
        raise ArithmeticError("Unreachable Lanczos limit")

    def tag(func, bond):
        @functools.wraps(func)
        def wrapped(*args):
            node, state = args[1:3] if bond else args[:2]
            shared.matched_node(state.node_idx[node])
            return func(*args)
        return wrapped

    def backward(state, op, env, coeff, tau, module, batched):
        # Exact time-reverse ordering of the forward postorder traversal.
        local = []
        def visit(node):
            buf, degree = module.evolve_1site(node,state,op,env,coeff,tau)
            if batched:
                state.set_node_tensor_batch(node,buf.reshape((state.nset,)+node.shape))
            else:
                node.tensor = buf.reshape(node.shape)
            local.append(degree)
            for child_id in reversed(range(len(node.children))):
                child = node.children[child_id]
                r = state.decompose_to_child(node,child_id)
                env.build_parent_environ_node(node,child_id,state,op)
                buf, degree = module.evolve_0site(r,child,state,op,env,coeff,-tau)
                state.merge_to_child(node,child_id,buf.reshape(r.shape))
                local.append(degree)
                visit(child)
                state.push_cano_to_parent(child)
                env.build_children_environ_node(child,state,op)
        visit(state.root)
        return local

    def svd_split(matrix, left, right, qntot, **options):
        if np.any(left) or np.any(right) or np.any(qntot) or options.get("system") != "L":
            raise ValueError("Expected a single zero-QN block")
        u,s,vh = xp.linalg.svd(xp.asarray(matrix),full_matrices=False)
        qn = np.zeros((s.size,1),dtype=int)
        return asnumpy(u),qn,asnumpy((s[:,None]*vh).T),qn

    tree.svd_qn = svd_split

    for module,batched in [(single,False)]:
        module.expm_krylov = lanczos
        module.evolve_0site = tag(module.evolve_0site,True)
        module.evolve_1site = tag(module.evolve_1site,False)
        module._tdvp_ps_backward = functools.partial(backward,module=module,batched=batched)
