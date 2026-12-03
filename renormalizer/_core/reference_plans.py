"""Compile the reference's operand/axis/output order once, before a native sweep.

No numerical arrays or Python callbacks are retained by these plans. In
particular, preserve opt_einsum's reduction-axis order instead of sorting it:
that order affects rounding in nearly rank-deficient initial QN blocks.
"""
from collections import Counter
import numpy as np
import opt_einsum as oe
from .engine import require


SITE = "abc,bdef,lfk,cek->adl"
BOND = "abc,lbk,ck->al"


def install_plan(context, equation, shapes, seen=None, direct=False):
    shapes = tuple(tuple(map(int, s)) for s in shapes)
    key = equation, shapes
    if seen is not None:
        if key in seen:
            return
        seen.add(key)
    if direct:
        inputs, output = equation.split("->")
        left, right = inputs.split(",")
        # Match matrix.multi_tensor_contract, including the set construction;
        # its operand order is not opt_einsum's binary operand order.
        inputs_set = set(left + right)
        removed = inputs_set - (inputs_set & set(" " + output))
        natural = "".join(x for x in left + right if x not in removed)
        if natural != output:
            raise ValueError("reference environment path has a non-natural output")
        definitions = [
            (
                0,
                1,
                [left.index(x) for x in removed],
                [right.index(x) for x in removed],
                list(range(len(output))),
            )
        ]
        require()._register_reference_plan(context, equation, shapes, definitions)
        return
    expression = oe.contract_expression(equation, *shapes, optimize="optimal")
    definitions = []
    for indices, removed, equation_step, _, blas in expression.contraction_list:
        left, right = equation_step.split("->")[0].split(",")
        output = equation_step.split("->")[1]
        if len(indices) != 2:
            raise NotImplementedError("reference plan requires binary contractions")
        if not blas or "EINSUM" in blas:
            raise NotImplementedError(
                "reference plan requires a BLAS contraction: " + equation_step
            )
        natural = "".join(x for x in left + right if x not in removed)
        definitions.append(
            (
                indices[0],
                indices[1],
                [left.index(x) for x in removed],
                [right.index(x) for x in removed],
                [natural.index(x) for x in output],
            )
        )
    require()._register_reference_plan(context, equation, shapes, definitions)


def install_mps_plans(context, mps, mpo):
    seen = set()
    bonds = [np.asarray(q).copy() for q in mps.qn]
    sigma = [np.asarray(mps._get_sigmaqn(i)).reshape(-1, len(mps.qntot)) for i in range(len(mps))]
    total = np.asarray(mps.qntot)
    operator_shapes = [tuple(w.shape) for w in mpo]

    def plan(equation, shapes):
        install_plan(context, equation, shapes, seen, direct=equation not in (SITE, BOND))

    def environments(i, dl, dr):
        wl, p, _, wr = operator_shapes[i]
        state = (dl, p, dr)
        plan("abc,adf->bcdf", [(dl, wl, dl), state])
        plan("bcdf,bdeg->cfeg", [(wl, dl, p, dr), (wl, p, p, wr)])
        plan("cfeg,ceh->fgh", [(dl, dr, p, wr), state])
        plan("fda,abc->fdbc", [state, (dr, wr, dr)])
        plan("fdbc,gdeb->fcge", [(dl, p, wr, dr), (wl, p, p, wr)])
        plan("fcge,hec->fgh", [(dl, dr, wl, p), state])

    def outer(a, b):
        return (a[:, None, :] + b[None, :, :]).reshape(-1, len(total))

    direction = bool(mps.to_right)
    # Include the initial dimensions and the structurally settled dimensions.
    for _ in range(4):
        for i in range(len(mps)):
            environments(i, len(bonds[i]), len(bonds[i + 1]))
        for i in range(len(mps)) if direction else reversed(range(len(mps))):
            dl, dr = len(bonds[i]), len(bonds[i + 1])
            wl, p, _, wr = operator_shapes[i]
            plan(SITE, [(dl, wl, dl), operator_shapes[i], (dr, wr, dr), (dl, p, dr)])
            left = outer(bonds[i], sigma[i]) if direction else bonds[i]
            right = bonds[i + 1] if direction else outer(sigma[i], bonds[i + 1])
            lc, rc = Counter(map(tuple, left)), Counter(map(tuple, right))
            new_left, new_right = [], []
            for q in sorted(lc):
                complement = tuple(total - np.asarray(q))
                count = min(lc[q], rc[complement])
                new_left.extend([q] * count)
                new_right.extend([complement] * count)
            rank = len(new_left)
            if direction and i != len(mps) - 1:
                environments(i, dl, rank)
                plan(BOND, [(rank, wr, rank), (dr, wr, dr), (rank, dr)])
                bonds[i + 1] = np.asarray(new_left)
            elif not direction and i != 0:
                environments(i, rank, dr)
                plan(BOND, [(dl, wl, dl), (rank, wl, rank), (dl, rank)])
                bonds[i] = np.asarray(new_right)
        direction = not direction
    return len(seen)
