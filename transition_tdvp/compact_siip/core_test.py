"""Regressions for the common force, physical sign and streaming contractions."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from ..general_offcritical.cluster_study import reference, generator
from ..general_offcritical.mpo import GeneratorSource
from ..pump_scaling.kernels import make_space, sylvester_action, round_tangent
from . import Config, MPOModel, SolverConfig, evolve, normalized_gram
from .action import InsertionAction
from .real_action import RealAction
from .source import FactorizedSource
from .tensor import distance


@pytest.mark.parametrize("n", [2, 4, 8])
def test_matvec_and_final_compression(n):
    x = reference(n, 0.1)
    space = make_space(x)
    rng = np.random.default_rng(18)
    reference_action = sylvester_action(space, x)
    reuse = RealAction(space, x)
    streamed = InsertionAction(space, x)
    for _ in range(3):
        v = rng.normal(size=space.dimension)
        expected = reference_action(v)
        np.testing.assert_allclose(reuse(v), expected, rtol=1e-12, atol=2e-12)
        np.testing.assert_allclose(streamed(v), expected, rtol=1e-12, atol=2e-12)
    expected, old = round_tangent(space, v, 8, return_info=True)
    actual, cut = reuse.finish(v, 8)
    assert distance(actual, expected) < 2e-12 * np.linalg.norm(v)
    assert cut["force_cut_norm"] == pytest.approx(old["force_cut_norm"], abs=1e-12)


def test_generic_opening_and_dissipative_evolution():
    from ..general_offcritical.cluster_study import local_terms

    n = 6
    x = reference(n, 0)
    model = MPOModel(x, generator(n), seed=local_terms(n))
    cfg = Config(
        cap=6,
        max_cap=6,
        adaptive_bond=False,
        opening=0.0,
        atol=5e-4,
        solver=SolverConfig(iterations=12, rtol=1e-5),
    )
    for t, y, record in evolve(model, 0.2, cfg):
        if record["accepted"]:
            assert distance(reference(n, t), y) < 0.002
    assert t == 0.2
    # Deliberately non-Hermitian factor exercises the complex adjoint in a stored Gram.
    rng = np.random.default_rng(176)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    h = matrix_to_mpo(a, 2, 4)
    root, _ = normalized_gram(h, 16)
    exact = a @ a.conj().T
    np.testing.assert_allclose(matrix(root), exact / np.linalg.norm(exact), atol=2e-14)
    with pytest.raises(ValueError, match="cap"):
        normalized_gram(h, 1)


def test_factorized_source_for_nonreal_jump_and_noncommuting_state():
    k = np.array([[0.2j, 1 + 0.4j], [0.3, -0.1j]])
    k2 = k.conj().T @ k
    L = np.kron(k, k.conj()) - 0.5 * (np.kron(k2, np.eye(2)) + np.kron(np.eye(2), k2.T))
    w = [L.reshape(1, 4, 4, 1), np.eye(4).reshape(1, 4, 4, 1)]
    x = reference(2, 0.3)
    full = matrix(x)
    rho = full @ full
    op = np.kron(k, np.eye(2))
    expected = op @ rho @ op.conj().T - 0.5 * (
        op.conj().T @ op @ rho + rho @ op.conj().T @ op
    )
    space = make_space(x)
    b = FactorizedSource(w)(x, space)
    np.testing.assert_allclose(
        b, space.encode(matrix_to_mpo(expected, 2, 4)), atol=3e-14
    )
    np.testing.assert_allclose(b, GeneratorSource(w)(x, space), atol=3e-14)


def test_stream_distance_for_nearly_identical_unnormalized_complex_roots():
    a = reference(5, 0.1)
    b = tn.scale(reference(5, 0.1), 1 + 3e-10j)
    assert distance(a, b) == pytest.approx(3e-10, abs=1e-15)
    assert distance(a, b) == pytest.approx(tn.distance(a, b), abs=1e-15)


def test_external_physical_opener_may_borrow_the_existing_work_bond():
    x = reference(4, 0.2)
    doubled = tn.scale(x, 2.0)
    model = MPOModel(doubled, generator(4), opening=lambda h, cap, work: (doubled, {}))
    budget = x.bond_dimension()
    assert budget > 1
    root, _ = model.open(0.01, 1, budget)
    assert model.norm(model.initial()) == pytest.approx(1)
    assert distance(root, x) < 1e-13
    with pytest.raises(ValueError, match="work bond"):
        model.open(0.01, 1, 1)


def test_finite_root_round_recovers_from_numpy_svd_nonconvergence(monkeypatch):
    from ..pump_scaling.kernels import round_root

    rng = np.random.default_rng(3251)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    root = matrix_to_mpo(a @ a.conj().T, 3, 8)
    expected, expected_cut = round_root(root, 3)
    assert expected_cut > 0

    def fail_finite_svd(core, **kwargs):
        assert np.isfinite(core).all()
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fail_finite_svd)
    actual, cut = round_root(root, 3)
    np.testing.assert_allclose(matrix(actual), matrix(expected), atol=1e-13)
    assert cut == pytest.approx(expected_cut, abs=1e-13)
