import numpy as np
import pytest
from ..root_only_certified.ring_tt import uniform
from ..root_only_certified.ring_observer import vector
from ..root_only_certified.ring_controls import stored
from ..root_only_certified.ring_native import OUT
from .ring_cross import values, interpolate
from .ring_force import (
    conditional_weights,
    conditional_apply,
    pair_weight,
    pair_tables,
    force,
)
from .ring_runs import LocalCheck, Case


def test_interpolated_ambient_nonseparable_signed_odd_function():
    n = 6
    a = np.random.default_rng(17).standard_normal(2**n)
    odd = np.array([bin(i).count("1") % 2 for i in range(2**n)], dtype=bool)
    a[~odd] = 0.0
    x, _ = interpolate(n, 8, lambda words: a[words])
    assert np.allclose(vector(x), a, atol=1e-12)
    ix = np.array([15, 1, 17, 32, 48, 51])
    np.testing.assert_allclose(values(x, ix), a[ix], atol=1e-12)


def test_positive_metrics_from_physical_marginals():
    folder = next(OUT.glob("N8_a0.44_D4_G_product_T8_h0.2*legacy"))
    _, x = stored(folder, 2.0)
    a = vector(x)
    p = (a * a).reshape((2,) * 8)
    indices = np.arange(256)
    bits = (indices[:, None] >> np.arange(7, -1, -1)) & 1
    for memory in (1, 2):
        tables = conditional_weights(x, memory)
        expected = np.ones(256)
        for j, w in enumerate(tables):
            start = max(0, j - memory)
            cols = [k for k in range(8) if not start <= k <= j]
            mass = p.sum(axis=tuple(cols)).reshape(-1, 2)
            q = mass / mass.sum(axis=1, keepdims=True)
            inv = 1 / np.sqrt(q)
            inv /= inv.max()
            np.testing.assert_allclose(w, inv, atol=1e-12)
            prev = (indices >> (8 - j)) % (len(w))
            expected *= inv[prev, bits[:, j]]
        np.testing.assert_allclose(
            vector(conditional_apply(x, tables)), expected * a, atol=1e-12
        )
    w = pair_tables(x)
    diagonal = np.ones(256)
    for j, block in enumerate(w):
        diagonal *= block[bits[:, 2 * j], bits[:, 2 * j + 1]]
    np.testing.assert_allclose(vector(pair_weight(x, w)), diagonal * a, atol=1e-12)


@pytest.mark.parametrize("cap", [4, 8])
def test_cross_preconditioner_resolves_own_equation(cap):
    n = 8
    folder = next(OUT.glob(f"N{n}_a0.44_D{cap}_G_product_T8_h0.2*legacy"))
    _, x = stored(folder, 2.0)
    from ..swssb import swssb_generator
    from ..spcg_galerkin_scaling.ring_force import forces

    z = vector(x)
    rhs = swssb_generator(n, 0.44) @ (z * z)
    for arm, method in (("A", "E-A"), ("G", "E-G")):
        star, _ = forces(z, x.a, rhs, method)
        actual, _, info = force(x, 0.44, arm, 32, "cross", 1e-9, 90)
        assert np.linalg.norm(vector(actual) - star) < 1e-7
        assert info["cross_samples"] > 0


def test_rejected_rational_proposal_retains_ledger():
    x = uniform(6)
    ledger = LocalCheck(Case(), x)
    old = ledger.upper
    prospective, upper = ledger.propose(x, x, 0.0, 0.1)
    assert prospective > old and float(upper) > 0.001
    assert ledger.upper == old


def test_translation_lower_matches_direct_rotation():
    from .ring_large import translation_lower

    rng = np.random.default_rng(921)
    raw = rng.normal(size=64)
    raw[[i for i in range(64) if bin(i).count("1") % 2 == 0]] = 0.0
    x, _ = interpolate(6, 8, lambda words: raw[words])
    exact = 0.5 * np.linalg.norm(raw - np.rollaxis(raw.reshape((2,) * 6), 0, 6).ravel())
    assert translation_lower(x) == pytest.approx(exact, abs=2e-12)
