"""S120 split, rank opening, root-only certification, and rejected-step tests."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..coherent_long_time import tdvp
from ..vacuum_spatial_tdvp.spin_native import native_open
from ..vacuum_spatial_tdvp.observers import _dense_root
from .spin_evolution import Config, evolve
from .spin_ledger import segment


def test_true_dilation_speed_bound():
    n = 4
    for s in (0.033, 0.12, 0.4):
        dt = 1e-5 * s
        f = (
            _dense_root("s120", n, (s + dt) ** 2)
            - _dense_root("s120", n, (s - dt) ** 2)
        ) / (2 * dt)
        assert np.linalg.norm(f) <= 2 * np.sqrt(n) + 1e-8


@pytest.mark.parametrize("arm", ["S-PCG", "S-II-P"])
def test_physical_lawson_convergence_and_no_observer(monkeypatch, arm):
    from ..vacuum_spatial_tdvp import observers

    reference = _dense_root("s120", 2, 0.125)

    def fail(*args, **kw):
        raise AssertionError("reference read by a physical stage")

    monkeypatch.setattr(observers, "score", fail)
    monkeypatch.setattr(observers, "_dense_root", fail)
    errors = []
    for mesh in (1.0, 0.5):
        cfg = Config(
            2,
            arm,
            4,
            4,
            mesh,
            0.125,
            range_check="spectrum",
            chart="auto",
            rk=2,
            rtol=1e-9,
            shift=1e-8,
            budget=20.0,
        )
        states, rows, result = evolve(cfg)
        assert result == "complete" and [r["kind"] for r in rows[:2]] == [
            "vacuum",
            "opening",
        ]
        assert len(states) == len(rows)
        for r in rows[2:]:
            assert len(r["stages"]) == 2 and np.isfinite(
                r["stages"][0]["full_residual"]
            )
        errors.append(np.linalg.norm(matrix(states[0.125]) - reference))
    assert errors[1] < 0.6 * errors[0]


def test_opposite_sign_same_density_requires_sign_term():
    before = tdvp.initial(2)
    t = 1 / 1024
    exact = _dense_root("s120", 2, t)
    incorrect = matrix_to_mpo(-exact, 2)
    (_, tel), _, audit = segment(before, incorrect, t, (0.0, 0.0), None, "none", True)
    assert audit["local_density"] < 1e-12 and tel < 1e-8
    assert audit["negative"] > 1 - 1e-12 and audit["upper"] >= 2 - 1e-10


def test_strict_rejected_opening_retains_initial_state():
    cfg = Config(2, "S-PCG", 1, 4, 1.0, 0.125, order=1, strict=1e-9)
    states, rows, status = evolve(cfg)
    assert tuple(states) == (0.0,) and status == "opening certificate"
    assert rows[-1]["kind"] == "rejected_opening"
    assert np.allclose(matrix(states[0.0]), matrix(tdvp.initial(2)))


def test_native_opening_refinement():
    n = 4
    h = 1 / 1024
    target = _dense_root("s120", n, h)
    errors = [
        np.linalg.norm(matrix(native_open(n, h, k, 16)[0]) - target) for k in (2, 4)
    ]
    assert errors[1] < 0.02 * errors[0]


def test_separable_sylvester_metric_and_counter_positivity():
    from .spin_metric import count_metric, local_spectrum

    rng = np.random.default_rng(21)
    xmat = np.ones((1, 1), complex)
    for j in range(4):
        u = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0]
        xmat = np.kron(xmat, (u * np.sqrt([0.12, 0.88])) @ u.conj().T)
    x = matrix_to_mpo(xmat, 4)
    y = rng.normal(size=xmat.shape) + 1j * rng.normal(size=xmat.shape)
    rhs = xmat @ y + y @ xmat
    answer = local_spectrum(x)(rhs)
    assert np.linalg.norm(answer - y) < 1e-10
    metric = count_metric(x, 9)
    result = matrix(metric(matrix_to_mpo(rhs, 4)))
    coefficient = np.vdot(y, result) / np.vdot(y, y)
    assert coefficient.real > 0 and np.linalg.norm(result - coefficient * y) < 1e-10
    z = rng.normal(size=y.shape) + 1j * rng.normal(size=y.shape)
    zy = matrix(metric(matrix_to_mpo(y, 4)))
    zz = matrix(metric(matrix_to_mpo(z, 4)))
    assert np.allclose(np.vdot(y, zz), np.vdot(zy, z)) and np.vdot(y, zy).real > 0


def test_binary_diagonal_environment_equals_uncompressed_invariant():
    from .spin_balance import contracted_diagonal, balanced
    from ..vacuum_spatial_tdvp.spin_balance import relative_diagonal, balance

    rng = np.random.default_rng(678)
    a = rng.normal(size=(32, 32)) + 1j * rng.normal(size=(32, 32))
    a = (a + a.conj().T) / 2
    x = matrix_to_mpo(a / np.linalg.norm(a), 5)
    assert (
        np.linalg.norm(matrix(contracted_diagonal(x)) - matrix(relative_diagonal(x)))
        < 1e-11
    )
    result, record = balanced(x, 16)
    old, r = balance(x, 16)
    assert (
        record["accepted"] == r["accepted"]
        and np.linalg.norm(matrix(result) - matrix(old)) < 1e-10
    )
