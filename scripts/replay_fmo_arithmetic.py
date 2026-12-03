"""Ablate reference floating-point operations on captured singleset inputs."""
import argparse
import json
from pathlib import Path
import renormalizer
import numpy as np
import cupy as cp
from scipy.linalg import eigh_tridiagonal
from renormalizer._core.engine import require, configure_reference_arithmetic
from renormalizer._core.reference_plans import install_plan, SITE
from renormalizer.mps.hop_expr import hop_expr
from renormalizer.mps.svd_qn import svd_qn
from renormalizer.lib import expm_krylov

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--trace", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
core = require()
ctx = core.Context(0)
configure_reference_arithmetic(ctx)


def t(a):
    return core.Tensor.from_numpy(np.asarray(a, dtype=complex), ctx)


def error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return dict(
        equal=bool(np.array_equal(a, b)),
        max_abs=float(np.max(np.abs(a - b))),
        norm=float(np.linalg.norm(a - b)),
    )


random = np.random.RandomState(819)
primitive = []
for n in [4, 64, 8192, 32768]:
    x = random.randn(n) + 1j * random.randn(n)
    y = random.randn(n) + 1j * random.randn(n)
    a, b = t(x), t(y)
    cx, cy = cp.asarray(x), cp.asarray(y)
    beta = 1.23456789
    alpha = -0.2198789
    primitive.append(
        dict(
            n=n,
            norm=error(a.norm(), float(cp.linalg.norm(cx))),
            dot=error(a.dot(b), complex(cp.vdot(cx, cy))),
            divide=error(core._reference_divide(a, beta).to_numpy(), cp.asnumpy(cx / beta)),
            residual=error(
                core._reference_residual(a.clone(), a, alpha, b, beta).to_numpy(),
                cp.asnumpy(cx - (np.float64(alpha) * cx + np.float64(beta) * cy)),
            ),
        )
    )
for n in [2, 7, 9, 17]:
    alpha = random.randn(n) * 0.01
    beta = random.rand(n - 1) * 0.01
    w, u = eigh_tridiagonal(alpha, beta)
    expected = u @ (1.123 * np.exp(-80j * w) * u[0])
    primitive.append(
        dict(
            n=n,
            weights=error(core._krylov_weights(alpha, beta, 1.123, -80j, True), expected),
            blas_weights=error(
                core._reference_weight_product(u.ravel(order="F"), 1.123 * np.exp(-80j * w) * u[0]),
                expected,
            ),
        )
    )
(args.output / "primitives.json").write_text(json.dumps(primitive, indent=2))
print(json.dumps(primitive, indent=2), flush=True)

records = []
for index in [0, 2, 4, 6, 8, 10, 14, 18, 22]:
    sample = np.load(args.trace / ("local-%04d.npz" % index))
    initial = sample["initial"]
    shape = initial.shape
    hop = hop_expr(
        cp.asarray(sample["left"]), cp.asarray(sample["right"]), [cp.asarray(sample["mpo"])], shape
    )
    expected, n = expm_krylov(
        lambda x: hop(x.reshape(shape)).ravel(), complex(sample["dt"]), initial.ravel()
    )
    expected = cp.asnumpy(expected).reshape(shape)
    left, right, total = sample["ql"], sample["qr"], sample["total"]
    system = str(sample["system"])
    direction = system == "L"
    ref = svd_qn(expected, left, right, total, QR=True, system=system, full_matrices=False)
    refbasis = ref[0] if direction else ref[2]
    install_plan(
        ctx, SITE, [sample["left"].shape, sample["mpo"].shape, sample["right"].shape, shape]
    )
    for flags in [0, 1, 2, 4, 8, 16, 32, 63, 127]:
        ctx.set_reference_flags(flags)
        operator = core.LocalOperator(t(sample["left"]), t(sample["right"]), t(sample["mpo"]))
        value, iterations = core.krylov(operator, t(initial), complex(sample["dt"]))
        actual = value.to_numpy()
        u, _, v, _ = core.qn_qr(
            value,
            left.reshape(-1, len(total)).tolist(),
            right.reshape(-1, len(total)).tolist(),
            total.tolist(),
            direction,
        )
        basis = (u if direction else v).to_numpy()
        records.append(
            dict(
                index=index,
                flags=flags,
                iterations=int(iterations),
                reference_iterations=int(n),
                error=error(actual, expected),
                subspace_error=float(
                    np.linalg.norm(basis - refbasis @ (refbasis.conj().T @ basis))
                ),
                saved_reference_error=error(expected, sample["evolved"]),
            )
        )
    (args.output / "replay.json").write_text(json.dumps(records, indent=2))
print(json.dumps(records, indent=2), flush=True)
