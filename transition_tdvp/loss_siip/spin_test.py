"""Small dense cross-checks of S120 inputs, projected forces and local controls."""
from unittest.mock import patch

import numpy as np
from factor_tdvp.tangent_solver import matrix

from ..unified_siip.solver import SolverConfig
from . import spin
from .spin_study import lift, pair_information


def test_physical_input_and_signed_distance():
    n = 4
    for prep in ("biased", "fair", "pair"):
        model = spin.Adapter(n, prep)
        with patch.object(spin, "reference", side_effect=AssertionError):
            x = model.initial()
        assert model.error(x, 0.) < 2e-13
        assert abs(model.error(model.scale(x, -1.), 0.) - 2.) < 2e-13
    for prep in ("biased", "fair", "pair"):
        model = spin.Adapter(8, prep)
        assert model.error(model.initial(), 0.) < 2e-13
    hadamard = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    u = np.kron(np.kron(hadamard, np.eye(4)), hadamard)
    p = u @ spin.pair_initial(n) @ u.T
    ends = spin.s120.reduced(p, n, [0, n - 1])
    np.testing.assert_allclose(ends, np.diag([.45, .05, .05, .45]), atol=1e-14)


def test_physical_force():
    # The full two-site chart is exact at n=2. The remote pair stays inside
    # its rank-2 chart. Neither force is allowed access to the observer.
    for n, prep, cap in [(2, "biased", 4), (6, "pair", 2)]:
        t = .125
        model = spin.Adapter(n, prep, t, cap)
        x = model.initial()
        with patch.object(spin, "reference", side_effect=AssertionError):
            f, info = model.force(x, t, cap, 2*cap, SolverConfig(32, 1e-10))
        h = 1e-5
        dx = (spin.reference(n, prep, t+h) - spin.reference(n, prep, t-h))/(2*h)
        assert info["converged"]
        np.testing.assert_allclose(matrix(f), dx, atol=1e-8)


def test_pair_first_and_ordered_lift():
    audit = []
    rows = list(lift(6, "pair", 0., .125, 4, audit))
    assert len(audit) == 7
    assert audit[0]["loss"] > .15
    assert audit[0]["best"] > .12
    assert max(row["rotation_distance"] for row in audit) < 1e-12
    np.testing.assert_allclose(sum(row["loss"] for row in audit),
                               pair_information(.8) - pair_information(.8*np.exp(-1)))
    assert abs(rows[-1]["motion"] - rows[-1]["error"]) < 1e-12
