"""Physical-site force, opening, sign and reference-isolation regressions."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from .pump_spatial import (
    coefficient,
    model,
    moments,
    opening,
    pair_action,
    run,
    tangent_force,
)
from .pump_projected import rhs
from ..spcg_galerkin_scaling.projected_solver import Problem


@pytest.mark.parametrize("n", [3, 4])
def test_physical_force_solves_sylvester_on_gaussian_path(n):
    chain = model(n)
    x = chain.reference_root(0.4)
    state = matrix_to_mpo(x, n)
    f = matrix(pair_action(state, coefficient(state)))
    np.testing.assert_allclose(x @ f + f @ x, chain.rhs(x @ x), atol=2e-14)
    np.testing.assert_allclose(f, f.conj().T, atol=1e-15)


def test_exact_contracted_tangent_rhs_on_non_gaussian_root():
    rng = np.random.default_rng(78)
    a = rng.normal(size=(16, 16))
    a = a @ a.T
    x = matrix_to_mpo(a / np.linalg.norm(a), 4)
    xhat = matrix(x)
    physical = matrix_to_mpo(model(4).rhs(xhat @ xhat), 4)
    problem = Problem(x, x, "none", 1e-12)
    np.testing.assert_allclose(
        rhs(problem.space, x), problem.space.encode(physical), atol=2e-14
    )
    _, receipt = tangent_force(x, 16, 8, True)
    assert receipt["projected_residual_after"] <= receipt["projected_residual_before"]


def test_vacuum_opening_particle_support_and_refinement():
    chain = model(4)
    err = []
    for h in (0.004, 0.002, 0.001):
        x = opening(4, h, 16)
        a = matrix(x)
        c, _ = moments(x)
        assert np.linalg.eigvalsh(a)[0] >= -2.0e-14
        w = (-1.0) ** np.arange(4) / 2
        assert abs(w @ c @ w) < 1e-14
        err.append(np.linalg.norm(a - chain.reference_root(h)))
    assert np.all(np.array(err[:-1]) / err[1:] > 5.4)


def test_actual_vacuum_and_restart_independence_of_reference(monkeypatch):
    from ..coherent import CoherentChain

    def fail(*args, **kwargs):
        raise AssertionError("offline oracle entered dynamics")

    for key in (
        "reference",
        "reference_root",
        "_modes",
        "_slater_blocks",
        "_fermion_power",
        "rhs",
    ):
        monkeypatch.setattr(CoherentChain, key, fail, raising=False)
    from . import pump_spatial

    monkeypatch.setattr(pump_spatial, "model", fail)
    checkpoints = list(run(3, 8, [0.001, 0.01], corrections=3, exact=True))
    assert [r[2]["kind"] for r in checkpoints] == ["vacuum", "opening", "tdvp"]
    assert checkpoints[-1][2]["steps"] >= 2
    assert np.linalg.norm(matrix(checkpoints[0][1])[1:]) == 0.0
    assert abs(np.linalg.norm(matrix(checkpoints[-1][1])) - 1) < 1e-13


def test_streamed_moments_and_spatial_projection():
    from .pump_spatial import moments_sweep

    x = opening(5, 0.002, 8)
    for actual, expected in zip(moments_sweep(x), moments(x)):
        np.testing.assert_allclose(actual, expected, atol=2e-14)
    plain, a = tangent_force(x, 8, 3, exact=True)
    streamed, b = tangent_force(x, 8, 3, exact=True, fast=True)
    np.testing.assert_allclose(matrix(streamed), matrix(plain), atol=2e-11)
    assert abs(a["projected_residual_after"] - b["projected_residual_after"]) < 1e-10


def test_time_and_rank_inputs():
    for kwargs in [dict(ds=0), dict(corrections=-2), dict(max_dt=-1), dict(trust=0)]:
        with pytest.raises(ValueError):
            list(run(3, 4, [0.1], **kwargs))


def test_physical_dark_retraction_mixed_sign_control():
    from .pump_spatial import empty_dark, retract_support

    n = 4
    p = matrix(empty_dark(n))
    rng = np.random.default_rng(785)
    y = rng.normal(size=(2**n, 2**n))
    x = y @ y.T
    x /= np.linalg.norm(x)
    corrected = matrix(retract_support(matrix_to_mpo(x, n), 16))
    target = p @ x @ p
    target /= np.linalg.norm(target)
    np.testing.assert_allclose(corrected, target, atol=2e-13)
