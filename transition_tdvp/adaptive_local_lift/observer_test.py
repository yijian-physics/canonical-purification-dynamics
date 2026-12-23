"""Cross-check the prefix bounds with an independent full-density trajectory."""

import numpy as np
import pytest
from ..dynamical_markov import model, reference as ref, lift as orig, lift_observe as score
from ..adaptive_spatial_siip.crossing_reference import matrix
from .large import Split
from .local import Adaptive, Policy
from .connected import schedule, geometry, execute, rotate, phases
from factor_tdvp.tangent_solver import matrix as unpack


@pytest.mark.parametrize("V", [0.0, 0.5])
def test_interior_prefix_bound(V):
    n = 7
    r = ref.rho(n, V, 0)
    oracle = Split(n, V)
    for t, h, flag in orig.grid([0.001, 0.01, 0.07], 0.05):
        for op in orig.strang(n, V, h):
            r = score.exact_op(r, op)
            z, b = oracle.advance(op)
            assert np.linalg.norm(ref.root(r) - matrix(z)) <= b + 2.0e-6


def test_heldout_rotation():
    n = 5
    axes = geometry(n)
    U = phases(axes[0])
    a = Adaptive(n)
    b = Adaptive(n)
    for op in schedule(n, 0.5, 0.001, axes) + orig.reconstruct(n, 1.2):
        a.step(op)
        execute(b, op, axes)
        assert np.linalg.norm(rotate(unpack(a.y), U) - unpack(b.y)) < 2e-6


def test_policy_charges_halo():
    x = Adaptive(8, Policy(impurity=-1.0))
    x.step(orig.Op("mix", 3, 2, 0.01))
    r = x.history[0]
    assert r["wide"] and r["r"] == 6 and r["width"] == 4
    assert x.p == Policy(impurity=-1.0) and not x.duplicate().p.fixed


def test_invalid_outside_support():
    for n in [5, 7, 9, 17, 65]:
        x = Adaptive(n)
        for j in (0, n // 2, n - 3):
            queried = []

            def track(a, k):
                queried.append((k, len(a).bit_length() - 1))
                return 0.75 * a + 0.25 * orig.flip(a, j - k, 3)

            x.update(j, 3, track)
            row = x.history[-1]
            assert row["r"] == max(i + w for i, w in queried) - min(i for i, w in queried) < n
            assert row["r"] <= 6 and row["width"] <= 4
