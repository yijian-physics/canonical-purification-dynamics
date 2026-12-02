"""Guard the scalable positive opening, projected solver, and physical S120 clock."""

from dataclasses import replace
import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, mpo, tn
from ..coherent_long_time import tdvp
from ..vacuum_spatial_tdvp.observers import _dense_root
from . import spin
from .spin_open import single_block
from .spin_krylov import regularized_arnoldi
from .spin_predict import excitation_prior


def test_local_opening_has_both_endpoint_channels_and_correct_basis():
    cfg = spin.Config(n=3, cap=4, work=8, window=3, factor_cap=4)
    x, a, r = spin.opening(cfg)
    exact = _dense_root("s120", 3, cfg.opening)
    assert np.linalg.norm(matrix(x) - exact) < 2e-10
    assert np.linalg.norm(matrix(x) - matrix(a) @ matrix(a).conj().T) < 1e-12
    assert r["local_dimension"] == 8


def test_single_sector_restores_the_leading_opening():
    cfg = spin.Config(n=6, cap=10, work=20, window=3, factor_cap=10)
    exact = _dense_root("s120", 6, cfg.opening)
    before, _, _ = spin.opening(replace(cfg, single=False))
    after, H, receipt = spin.opening(cfg)
    assert np.linalg.norm(matrix(after) - exact) < 0.15 * np.linalg.norm(
        matrix(before) - exact
    )
    ev = np.linalg.eigvalsh(matrix(after))
    assert np.linalg.norm(np.minimum(ev, 0)) <= receipt["negative_upper"] + 1e-12
    assert tn.distance(after, tdvp.multiply(H, mpo.adjoint(H))) == pytest.approx(
        receipt["negative_upper"], abs=5e-14
    )


def test_arnoldi_regularized_force_and_zero_target():
    rng = np.random.default_rng(32)
    k = rng.standard_normal((7, 7))
    k = (k + k.T) / 2
    m = np.diag(np.exp(np.linspace(-2, 2, 7)))
    b = rng.normal(size=7)
    prior = rng.normal(size=7)
    mu = 0.03
    v, _ = regularized_arnoldi(lambda x: k @ x, lambda x: m @ x, b, prior, mu, 7, 1e-14)
    assert np.linalg.norm(np.linalg.solve(k @ k + mu**2 * np.eye(7), k @ b) - v) < 2e-10
    zero, _ = regularized_arnoldi(
        lambda x: k @ x, lambda x: m @ x, np.zeros(7), prior, mu, 7, 1e-14
    )
    np.testing.assert_array_equal(zero, np.zeros(7))


def test_progression_uses_bounded_physical_tensors(monkeypatch):
    from ..optimized_comparison import force_center
    from ..vacuum_spatial_tdvp import spin_native, observers
    from ..spcg_galerkin_scaling import projected_solver

    def forbidden(*args, **kwargs):
        raise AssertionError("full-chain conversion")

    monkeypatch.setattr(tn.MPS, "dense", forbidden)
    monkeypatch.setattr(force_center, "solve", forbidden)
    monkeypatch.setattr(spin_native, "opening_sparse", forbidden)
    monkeypatch.setattr(projected_solver, "explicit_system", forbidden)
    monkeypatch.setattr(observers, "_dense_root", forbidden)
    cfg = spin.Config(
        n=12,
        cap=3,
        work=5,
        target=0.00105,
        window=2,
        factor_cap=3,
        iterations=2,
        excitation_until=0.01,
    )
    roots = list(spin.trajectory(cfg))
    assert [s[2]["kind"] for s in roots] == ["vacuum", "opening", "tdvp"]
    assert roots[-1][0] == cfg.target
    assert max(v.bond_dimension() for _, v, _ in roots) <= cfg.cap
    assert roots[-1][2]["stages"][0]["dimension"] <= 16 * cfg.n * cfg.cap**2


def test_predictor_is_hermitian_and_radially_orthogonal():
    cfg = spin.Config(n=5, cap=5, work=10)
    x, _, _ = spin.opening(cfg)
    f = excitation_prior(x, cfg.opening, 20)
    assert tn.distance(f, mpo.adjoint(f)) < 1e-9
    assert abs(tn.overlap(x, f)) < 1e-7


def test_direct_projected_postcut_audit_agrees_with_full_contraction():
    cfg = spin.Config(
        n=4, cap=5, work=8, window=2, iterations=4, rk=1, metric="identity"
    )
    x, _, _ = spin.opening(cfg)
    f, raw = spin.velocity(x, cfg, t=cfg.opening)
    g, lean = spin.velocity(x, replace(cfg, full_audit=False), t=cfg.opening)
    assert tn.distance(f, g) < 2e-10
    assert lean["full"] is None
    assert lean["projected"] == pytest.approx(raw["projected"], rel=1e-9, abs=1e-11)


def test_one_excitation_middle_schmidt_floor():
    from .spin_representation import middle_tail
    from ..vacuum_spatial_tdvp.observers import _spin_sector
    from ..vacuum_spatial_tdvp.control import interleave

    n = 6
    words, root, _, _ = _spin_sector(n, 0.0003, n + 1)
    labels = words @ (1 << np.arange(n - 1, -1, -1))
    dense = np.zeros((2**n, 2**n))
    dense[np.ix_(labels, labels)] = root
    s = np.linalg.svd(interleave(dense, n).reshape(4 ** (n // 2), -1), compute_uv=False)
    for cap in (1, 2, 5, 8):
        assert middle_tail(root, n, cap) == pytest.approx(
            np.linalg.norm(s[cap:]), abs=1e-12
        )
