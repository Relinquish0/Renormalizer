"""Replay native kernels on identical inputs from the first Python FMO sweep."""
import argparse
import ast
import json
import os
from pathlib import Path

import renormalizer
import numpy as np
from renormalizer import Mps
from renormalizer._core.engine import require
from renormalizer.mps.matrix import asnumpy, asxp
import renormalizer.mps.mps as mps_module
import renormalizer.mps.svd_qn as qn_module
import renormalizer.transport as transport

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--example", type=Path, required=True)
parser.add_argument("--initial", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
example, initial = args.example.resolve(), args.initial.resolve()
outdir = args.output.resolve()
outdir.mkdir(parents=True, exist_ok=True)
Original = transport.ChargeDiffusionDynamics


class Frozen(Original):
    def init_mps(self):
        super().init_mps()
        state = Mps.load(self.model, str(initial))
        state.qn = [np.asarray(q, dtype=int) for q in state.qn]
        state.evolve_config = self.evolve_config
        state.compress_config = self.compress_config
        return state

    def process_mps(self, state):
        pass

    def evolve(self, **kw):
        return self


transport.ChargeDiffusionDynamics = Frozen
tree = ast.parse(example.read_text())
for node in ast.walk(tree):
    if isinstance(node, ast.keyword) and node.arg == "max_bonddim":
        node.value.value = 64
os.chdir(example.parent)
scope = {"__name__": "__main__", "__file__": str(example)}
exec(compile(tree, str(example), "exec"), scope)
job = scope["ct"]
core, context = require(), require().Context(0)
original_hop = mps_module.hop_expr
original_krylov = mps_module.expm_krylov
original_qr = qn_module.svd_qn
active = {}
records = []


def tensor(a):
    return core.Tensor.from_numpy(np.asarray(asnumpy(a), dtype=np.complex128), context)


def hop(left, right, operators, shape, *a, **kw):
    expr = original_hop(left, right, operators, shape, *a, **kw)
    active.clear()
    active.update(
        left=asnumpy(left),
        right=asnumpy(right),
        operators=[asnumpy(x) for x in operators],
        shape=tuple(shape),
        expr=expr,
    )
    if operators:
        native = core.LocalOperator(tensor(left), tensor(right), tensor(operators[0]))
    else:
        native = core.LocalOperator(tensor(left), tensor(right))
    active["native"] = native
    return expr


def krylov(func, dt, start, *a, **kw):
    result, iterations = original_krylov(func, dt, start, *a, **kw)
    source = asnumpy(start).reshape(active["shape"])
    native, n = core.krylov(active["native"], tensor(source), complex(dt))
    output = native.to_numpy()
    reference = asnumpy(result).reshape(source.shape)
    ref_mv = asnumpy(active["expr"](asxp(source)))
    native_mv = active["native"].apply(tensor(source)).to_numpy()
    path = getattr(active["expr"], "contraction_list", None)
    record = dict(
        index=len(records),
        shape=list(source.shape),
        site=bool(active["operators"]),
        iterations=int(iterations),
        native_iterations=int(n),
        matvec_error=float(np.linalg.norm(native_mv - ref_mv)),
        krylov_error=float(np.linalg.norm(output - reference)),
        relative_krylov_error=float(np.linalg.norm(output - reference) / np.linalg.norm(reference)),
        path=repr(path),
    )
    records.append(record)
    active.update(native_result=output, record=record, start=source, dt=dt)
    return result, iterations


def projection_error(reference, value):
    return float(np.linalg.norm(value - reference @ (reference.conj().T @ value)))


def qr(a, left, right, total, *pos, **kw):
    result = original_qr(a, left, right, total, *pos, **kw)
    if not kw.get("QR") or not active.get("operators"):
        return result
    l = np.asarray(left).reshape(-1, len(total)).tolist()
    r = np.asarray(right).reshape(-1, len(total)).tolist()
    direction = kw["system"] == "L"
    u, ql, v, qr = core.qn_qr(tensor(a), l, r, np.asarray(total).tolist(), direction)
    u, v = u.to_numpy(), v.to_numpy()
    assert ql == [list(q) for q in result[1]] and qr == [list(q) for q in result[3]]
    native_u, _, native_v, _ = core.qn_qr(
        tensor(active["native_result"]), l, r, np.asarray(total).tolist(), direction
    )
    ref_basis = result[0] if direction else result[2]
    same_basis = u if direction else v
    native_basis = native_u.to_numpy() if direction else native_v.to_numpy()
    record = active["record"]
    matrix = a.reshape(len(l), len(r))
    spectra = []
    for q in sorted(set(map(tuple, l))):
        il = np.flatnonzero(np.all(np.asarray(l) == q, axis=1))
        ir = np.flatnonzero(np.all(np.asarray(r) == np.asarray(total) - q, axis=1))
        if len(ir):
            s = np.linalg.svd(matrix[np.ix_(il, ir)], compute_uv=False)
            spectra.append(
                dict(
                    charge=q,
                    shape=[len(il), len(ir)],
                    largest=float(s[0]),
                    smallest=float(s[-1]),
                    below_epsilon=int(np.sum(s < s[0] * np.finfo(float).eps)),
                )
            )
    record.update(
        qr_u_error=float(np.linalg.norm(u - result[0])),
        qr_v_error=float(np.linalg.norm(v - result[2])),
        identical_input_subspace_error=projection_error(ref_basis, same_basis),
        propagated_subspace_error=projection_error(ref_basis, native_basis),
        spectra=spectra,
        direction=kw["system"],
    )
    if record["index"] < 24 or (
        record["index"] < 120 and record["propagated_subspace_error"] > 0.1
    ):
        np.savez(
            outdir / ("local-%04d.npz" % record["index"]),
            left=active["left"],
            right=active["right"],
            mpo=active["operators"][0],
            initial=active["start"],
            evolved=a,
            native_evolved=active["native_result"],
            ql=left,
            qr=right,
            total=total,
            dt=active["dt"],
            system=kw["system"],
        )
    (outdir / "trace.json").write_text(json.dumps(records, indent=2))
    return result


mps_module.hop_expr = hop
mps_module.expm_krylov = krylov
qn_module.svd_qn = qr
state = job.latest_mps.evolve(job.mpo, 160)
(outdir / "trace.json").write_text(json.dumps(records, indent=2))
state.dump(str(outdir / "reference-1.npz"))
print(
    json.dumps(
        dict(
            complete=True,
            solves=len(records),
            max_matvec_error=max(x["matvec_error"] for x in records),
            max_krylov_error=max(x["krylov_error"] for x in records),
            max_same_input_qr=max(x.get("qr_u_error", 0) + x.get("qr_v_error", 0) for x in records),
            max_subspace_error=max(x.get("propagated_subspace_error", 0) for x in records),
        ),
        indent=2,
    )
)
