"""The original Python TTNS API remains usable without the optional engine."""
import renormalizer
import numpy as np
from renormalizer import BasisSHO, Op
from renormalizer.tn import BasisTree, TTNS, TTNO
from renormalizer.utils import EvolveConfig, EvolveMethod


def test_ttns_python_without_native(monkeypatch):
    from renormalizer._core import engine
    from renormalizer._core.ttns import available
    monkeypatch.setattr(engine, 'native', None)
    assert not available()
    basis = BasisTree.linear([BasisSHO('v', 1, 2)])
    state = TTNS(basis).to_complex()
    state.evolve_config = EvolveConfig(EvolveMethod.tdvp_ps, adaptive=False)
    operator = TTNO(basis, [Op(r'b^\dagger + b', 'v')])
    result = state.evolve(operator, .02, normalize=False)
    np.testing.assert_allclose(result.todense().reshape(-1),
                               [np.cos(.02), -1j*np.sin(.02)], rtol=1e-10, atol=1e-12)
