"""Dense finite-system validation of the modified pump and its signed tests."""

from itertools import islice

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn

from ..coherent import _CREATE, _spin_at
from ..coherent_long_time.pump import basis_rows
from ..spcg_galerkin_scaling.charge_frame import make_space
from ..spcg_galerkin_scaling.projected_solver import columns
from . import pump
from .pump_study import dense_root


def dense_rhs(n, gamma, rho):
    sites = [_spin_at(n, i, _CREATE, True).toarray() for i in range(n)]
    jumps = [a + b for a, b in zip(sites, sites[1:])] + [
        np.sqrt(gamma) * a for a in sites
    ]
    out = np.zeros_like(rho)
    for j in jumps:
        loss = j.conj().T @ j
        out += j @ rho @ j.conj().T - 0.5 * (loss @ rho + rho @ loss)
    return out


@pytest.mark.parametrize("gamma", [0.0, 0.25, 1.0])
def test_orbital_rates_modes_and_full_density_channel(gamma):
    n, t = 3, 0.27
    from ..vacuum_spatial_tdvp.pump_spatial import gain

    u = basis_rows(n, np.arange(n))
    g = gain(n) + gamma * np.eye(n)
    np.testing.assert_allclose(u.T @ g @ u, np.diag(pump.rates(n) + gamma), atol=1e-14)
    initial = np.zeros((2**n, 2**n))
    initial[0, 0] = 1.0
    y = solve_ivp(
        lambda _, z: dense_rhs(n, gamma, z.reshape(initial.shape)).ravel(),
        (0, t),
        initial.ravel(),
        rtol=1e-10,
        atol=1e-12,
    )
    x = dense_root(n, t, gamma)
    np.testing.assert_allclose(x @ x, y.y[:, -1].reshape(x.shape), atol=1e-10)
    if gamma > 0:
        assert np.min(np.linalg.eigvalsh(x)) > 0


@pytest.mark.parametrize("n,gamma", [(3, 0.25), (4, 1.0)])
def test_modified_source_full_frame_and_postcut_residual(n, gamma):
    rng = np.random.default_rng(20261)
    a = rng.normal(size=(2**n,) * 2) + 1j * rng.normal(size=(2**n,) * 2)
    a = a + a.conj().T
    x = matrix_to_mpo(a / np.linalg.norm(a), n)
    space = make_space(x)
    shape = columns(space)
    exact = dense_rhs(n, gamma, matrix(x) @ matrix(x))
    b = (shape.conj().T @ exact.ravel()).real
    np.testing.assert_allclose(pump.projected_rhs(x, space, gamma), b, atol=3e-13)
    c = pump.Config(n=n, cap=16, work=24, gamma=gamma, predictor=False, iterations=6)
    f, r = pump.force(x, c)
    xx, ff = matrix(x), matrix(f)
    computed = (shape.conj().T @ (xx @ ff + ff @ xx - exact).ravel()).real
    assert np.linalg.norm(computed) == pytest.approx(r["stored_residual"], abs=4e-13)


def test_positive_opening_and_branch_sensitive_witness():
    c = pump.Config(n=4, cap=8, work=12)
    x, log = pump.prepare(c, 0.02)
    y = dense_root(4, 0.02, c.gamma)
    error = np.linalg.norm(matrix(x) - y)
    assert error <= log["signed_opening_bound"] + 1e-12
    for trial in [x, tn.scale(x, -1.0)]:
        r = pump.signed_interval(trial, 0.02, c.gamma, 8)
        e = np.linalg.norm(matrix(trial) - y)
        assert r["lower"] - 2e-12 <= e <= r["upper"] + 2e-12
    assert r["lower"] > 1.99


def test_physical_step_without_large_reference_and_target_rollback(monkeypatch):
    c = pump.Config(n=8, cap=4, work=6, order=2)
    monkeypatch.setattr(
        tn.MPS, "dense", lambda *_: pytest.fail("dense root on physical path")
    )
    records = list(islice(pump.evolve(c, [0.002]), 3))
    assert records[-1][2]["kind"] == "smooth"
    assert records[-1][1].bond_dimension() <= 4
    rejected = list(pump.evolve(c, [0.01], target=1e-12, witness_bond=2, retries=1))
    assert len(rejected) == 3 and rejected[-1][0] == 0.0
    assert rejected[-1][1] is rejected[0][1] and not rejected[-1][2]["accepted"]
    with pytest.raises(ValueError):
        pump.Config(gamma=1.0, dark=True)


def test_schmidt_floor_on_perturbed_root_matches_physical_cut_svd():
    from ..coherent_long_time.pump_schmidt import schmidt_mpo

    n, gamma, t, cap = 5, 0.25, 0.42, 4
    target = dense_root(n, t, gamma)
    pairs = target.reshape((2,) * (2 * n)).transpose(
        [k for j in range(n) for k in (j, j + n)]
    )
    tails = [
        np.linalg.norm(np.linalg.svd(pairs.reshape(4**j, -1), compute_uv=False)[cap:])
        for j in range(1, n)
    ]
    x, info = schmidt_mpo(pump.reference(n, t, gamma), cap)
    assert info["cut_lower"] == pytest.approx(max(tails), abs=2e-12)
    assert np.linalg.norm(matrix(x) - target) <= info["signed_export_upper"] + 3e-12
