import numpy as np
import pytest
from dataclasses import replace
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..scalable_siip import spin as original
from . import spin, spin_score, spin_guard


def symbols(n):
    bit = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return 1.0 - 2.0 * bit


@pytest.mark.parametrize("g", [0.0, 0.25, 1.0])
def test_boundaries_generator_and_full_channel(g):
    n = 4
    z = symbols(n)
    jumps = [
        z[:, 0],
        z[:, -1],
        *(z[:, i] + z[:, i + 1] for i in range(n - 1)),
        *(np.sqrt(g) * a for a in z.T),
    ]
    rate = sum((a[:, None] - a[None, :]) ** 2 / 2 for a in jumps)
    rng = np.random.default_rng(401)
    a = rng.normal(size=(1 << n, 1 << n)) + 1j * rng.normal(size=(1 << n, 1 << n))
    x = matrix_to_mpo(a, n, 16)
    np.testing.assert_allclose(matrix(spin.generator(x, g)), -rate * a, atol=2e-13)
    np.testing.assert_allclose(
        matrix(spin.channel(x, 0.13, g)), np.exp(-0.13 * rate) * a, atol=2e-14
    )
    off = rate[rate > 0]
    assert np.isclose(off.min(), 4 + 2 * g)
    np.testing.assert_allclose(
        spin.local_channel(n, 0.13, g), np.exp(-0.13 * rate) / (1 << n)
    )


def test_pos_branch_and_positive_time_reference():
    cfg = spin.Config(
        n=4, cap=16, work=32, window=4, factor_cap=16, gamma=1.0, opening=0.01
    )
    x, _, _ = spin.opening(cfg)
    ref = spin_score.dense_root(4, 0.01, 1.0)
    np.testing.assert_allclose(ref, spin_score.dense_blocks(4, 0.01, 1.0), atol=2e-13)
    assert np.linalg.norm(matrix(x) - ref) < 2e-12
    assert np.linalg.eigvalsh(matrix(x)).min() > 0
    for y in (x, tn.scale(x, -1.0)):
        for cap in (5, 16):
            e = spin_score.enclose(y, 0.01, 1.0, sector_limit=cap)
            d = np.linalg.norm(matrix(y) - ref)
            assert e["lower"] - 3e-10 <= d <= e["upper"] + 3e-10


def test_zero_rate_reproduces_original_projected_trajectory():
    cfg = spin.Config(n=4, cap=5, work=10, window=2, gamma=0.0, rk=2, iterations=16)
    x, _, _ = spin.opening(cfg)
    y, _, _ = original.opening(cfg)
    np.testing.assert_allclose(matrix(x), matrix(y), atol=5e-13)
    a, _, _ = spin.step(x, cfg.opening, 0.0004, cfg)
    b, _, _ = original.step(y, cfg.opening, 0.0004, cfg)
    np.testing.assert_allclose(matrix(a), matrix(b), atol=1e-10)


def test_guard_rejection_and_signed_partial_trace_check():
    cfg = spin.Config(n=4, gamma=1.0, opening=0.001, target=0.02, cap=3, work=6)
    rows = list(spin_guard.evolve(cfg, 1e-13, sector_limit=1, retries=1))
    assert (
        len(rows) == 3
        and rows[-1][2]["stop"]
        and rows[-1][1] is rows[0][1]
        and rows[-1][0] == 0
    )
    gen = np.random.default_rng(442)
    a = gen.normal(size=(16, 16)) + 1j * gen.normal(size=(16, 16))
    a /= np.linalg.norm(a)
    x = matrix_to_mpo(a, 4, 16)
    e = spin_score.enclose(x, 0.2, 1.0, sector_limit=5)
    d = np.linalg.norm(a - spin_score.dense_root(4, 0.2, 1.0))
    assert e["lower"] <= d <= e["upper"]
    for rate in (-1.0, np.nan):
        with pytest.raises(ValueError):
            replace(cfg, gamma=rate)


def test_alternate_site_marginal_and_condition_floor():
    from .spin_verify import conditioning

    for g in (0.0, 1.0):
        n, t = 5, 0.15
        rho = spin.local_channel(n, t, g)
        kept = [0, 2, 4]
        axes = kept + [1, 3]
        rr = (
            rho.reshape([2] * (2 * n))
            .transpose(axes + [n + j for j in axes])
            .reshape(8, 4, 8, 4)
        )
        marginal = np.trace(rr, axis1=1, axis2=3)
        local = spin.local_channel(1, t, g)
        prod = np.kron(np.kron(local, local), local)
        np.testing.assert_allclose(marginal, prod, atol=2e-15)
        s = np.linalg.eigvalsh(rho)
        assert 0.5 * np.log10(s[-1] / s[0]) >= conditioning(n, t, g) - 2e-14
