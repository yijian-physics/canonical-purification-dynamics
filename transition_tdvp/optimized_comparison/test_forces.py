"""The independent controls here may expand tiny Hilbert spaces."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..spcg_galerkin_scaling.projected_solver import Problem
from .force_metric import pair_maps, ambient_action, projected_action
from .frozen_forces import correlated, resolved
from .forces import solve_force


def sample(n):
    rng = np.random.default_rng(19)
    z = rng.normal(size=(2**n, 2**n)) + 1j * rng.normal(size=(2**n, 2**n))
    x = z @ z.conj().T + 2 * np.eye(2**n)
    x /= np.linalg.norm(x)
    y = rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape)
    y += y.conj().T
    y -= x * np.vdot(x, y).real
    r = x @ y + y @ x
    return matrix_to_mpo(x, n), matrix_to_mpo(r, n), y


@pytest.mark.parametrize("arm", ["S-PCG", "S-II-P"])
@pytest.mark.parametrize("chart", ["native", "auto", "split"])
def test_complete_complex_force(arm, chart):
    x, r, want = sample(3)
    f, d = solve_force(
        x,
        r,
        arm,
        work=16,
        rtol=1e-10,
        maxiter=100,
        metric="product",
        chart=chart,
        range_check="spectrum",
        restart=64,
    )
    assert d["positive_range"]
    assert np.linalg.norm(matrix(f) - want) < 1e-7
    assert np.isclose(
        d["full_residual"],
        np.linalg.norm(matrix(x) @ matrix(f) + matrix(f) @ matrix(x) - matrix(r)),
        atol=2e-12,
    )
    assert d["chart"] == ("saturated" if chart == "auto" else chart)


def test_distinct_restricted_equations_and_true_postcut_defect():
    x = correlated(5)
    a = matrix(x)
    from ..coherent import make_fermion

    rhs = matrix_to_mpo(make_fermion(5).rhs(a @ a), 5)
    ref, meta = resolved(x, rhs)
    assert 0.06 < meta["relative_order_gap"] < 0.09
    for arm in ("S-PCG", "S-II-P"):
        f, z = solve_force(
            x,
            rhs,
            arm,
            work=16,
            force_cap=32,
            metric="product",
            rtol=1e-9,
            maxiter=90,
            chart="auto",
            range_check="spectrum",
            restart=64,
        )
        assert z["chart"] == ("saturated" if arm == "S-PCG" else "native")
        assert np.linalg.norm(matrix(f) - ref[arm]) < 1e-7
    cut, z = solve_force(
        x,
        rhs,
        "S-II-P",
        work=16,
        force_cap=1,
        rtol=1e-10,
        maxiter=75,
        metric="pair",
        positive=True,
    )
    r = a @ matrix(cut) + matrix(cut) @ a - matrix(rhs)
    assert np.isclose(z["full_residual"], np.linalg.norm(r), rtol=1e-11)
    assert np.isclose(
        z["projected_residual"],
        np.linalg.norm(
            Problem(x, rhs, "none", 1e-12).space.encode(matrix_to_mpo(r, 5))
        ),
        rtol=1e-11,
    )


@pytest.mark.parametrize("arm", ["S-PCG", "S-II-P"])
def test_signed_singular_pseudoinverse_and_removed_source(arm):
    x = np.diag([0.6, -0.6, np.sqrt(0.28), 0.0])
    a = matrix_to_mpo(x, 2)
    y = np.zeros(x.shape)
    y[0, 2] = y[2, 0] = 0.5
    r = x @ y + y @ x
    r[0, 1] = r[1, 0] = 0.2
    r[3, 3] = 0.3
    prior = matrix_to_mpo(np.diag([0.0, 0.0, 0.0, 10.0]), 2)
    f, z = solve_force(
        a,
        matrix_to_mpo(r, 2),
        arm,
        work=4,
        maxiter=60,
        prior=prior,
        rtol=1e-9,
        range_check="spectrum",
    )
    assert not z["warm_used"] and not z["positive_range"]
    assert z["method"] in ("ambient_cgls", "projected_lsmr")
    assert np.linalg.norm(matrix(f) - y) < 2e-6
    assert np.isclose(z["full_residual"], np.sqrt(0.17), atol=1e-10)
    assert np.allclose(x @ x, abs(x) @ abs(x)) and np.linalg.norm(x - abs(x)) > 1.0


def test_pair_metric_symmetric_positive_and_projected_contraction():
    x, r, _ = sample(3)
    p = Problem(x, r, "none", 1e-12)
    m = projected_action(p)
    g = np.random.default_rng(654)
    a, b = g.normal(size=(2, len(p.b)))
    assert np.isclose(a @ m(b), b @ m(a), atol=1e-11)
    assert a @ m(a) > 0
    exact = p.space.encode(ambient_action(pair_maps(x), p.space.decode(a)))
    assert np.linalg.norm(m(a) - exact) < 2e-11


def test_incomplete_split_never_replaces_projected_operator():
    from ..coherent import make_s120

    x = correlated(5)
    a = matrix(x)
    r = matrix_to_mpo(make_s120(5).rhs(a @ a), 5)
    v, z = solve_force(
        x, r, "S-II-P", work=16, maxiter=12, range_check="spectrum", chart="split"
    )
    assert z["chart"] == "native"
    assert z["dimension"] < 4**x.n


@pytest.mark.parametrize("name", ["charge-spectrum", "local-spectrum"])
@pytest.mark.parametrize("arm", ["S-PCG", "S-II-P"])
def test_model_surrogate_preserves_target(name, arm):
    x, r, target = sample(3)
    f, z = solve_force(
        x,
        r,
        arm,
        work=16,
        maxiter=100,
        rtol=1e-10,
        positive=True,
        metric=name,
        chart="split",
        restart=64,
    )
    assert z["metric"] == name
    assert z["chart"] == ("native" if name == "charge-spectrum" else "split")
    assert np.linalg.norm(matrix(f) - target) < 1e-7


def test_indefinite_audited_minres_uses_original_equation():
    x = np.diag([-0.40, 0.21, 0.13, 0.92])
    x /= np.linalg.norm(x)
    v = np.zeros(x.shape)
    v[0, 1] = v[1, 0] = 0.5
    f, z = solve_force(
        matrix_to_mpo(x, 2),
        matrix_to_mpo(x @ v + v @ x, 2),
        "S-II-P",
        work=4,
        maxiter=50,
        rtol=1e-12,
        range_check="spectrum",
        chart="split",
    )
    assert not z["positive_range"] and z["minimum_pair_sum"] > 0.05
    assert z["method"].endswith("minres")
    assert np.linalg.norm(matrix(f) - v) < 1e-9


@pytest.mark.parametrize("arm", ["S-PCG", "S-II-P"])
@pytest.mark.parametrize("chart", ["native", "split"])
def test_shifted_pair_cancellation_overrides_declared_range(arm, chart):
    eig = np.array([-0.5, -0.1, 0.3, 0.4])
    norm = np.linalg.norm(eig)
    x = np.diag(eig / norm)
    a = matrix_to_mpo(x, 2)
    shift = 0.2 / norm
    y = np.zeros_like(x)
    y[2, 3] = y[3, 2] = 0.6
    wrong = np.zeros_like(y)
    wrong[0, 2] = wrong[2, 0] = 0.25
    rhs = matrix_to_mpo(x @ y + y @ x + shift * y + wrong, 2)
    f, z = solve_force(
        a,
        rhs,
        arm,
        work=4,
        prior=matrix_to_mpo(y + wrong, 2),
        maxiter=60,
        shift=shift,
        metric="product",
        rtol=1e-11,
        chart=chart,
        range_check="spectrum",
        range_policy="conservative",
        positive=True,
        compatible=True,
    )
    assert z["range_declaration_overridden"] and not z["warm_used"]
    assert z["shifted_nullity"] == 3
    assert np.isclose(z["null_source_norm"], np.linalg.norm(wrong))
    assert np.linalg.norm(matrix(f) - y) < 2e-10
    assert np.isclose(z["full_residual"], np.linalg.norm(shift * y + wrong))


def test_restricted_shifted_range_vs_blind_warm_start():
    a = -np.eye(16) / 4
    x = matrix_to_mpo(a, 4)
    rng = np.diag(np.tile([0.25, -0.25], 8))
    prior = matrix_to_mpo(rng, 4)
    zero = matrix_to_mpo(np.zeros_like(a), 4)
    for arm in ("S-PCG", "S-II-P"):
        warm, z = solve_force(
            x, zero, arm, work=8, prior=prior, shift=0.5, chart="native", maxiter=4
        )
        assert z["shift_assumed_invertible"] and z["warm_used"]
        assert np.linalg.norm(matrix(warm) - rng) < 1e-12
        for check in ("tensor", "spectrum"):
            f, z = solve_force(
                x,
                zero,
                arm,
                work=8,
                prior=prior,
                shift=0.5,
                range_check=check,
                range_policy="conservative",
                maxiter=4,
            )
            assert not z["warm_used"] and np.linalg.norm(matrix(f)) < 1e-12
            if check == "spectrum" and arm == "S-II-P":
                assert z["range_audit"] == "projected_pairs"
                assert z["shifted_nullity"] == z["dimension"] < 4**4
