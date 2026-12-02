import numpy as np
from scipy.linalg import solve_sylvester

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from transition_tdvp.davidson_mpo import davidson_force_mpo
from transition_tdvp.davidson_mpo_check import check


def test_mpo_davidson_matches_ambient_sylvester_and_improves_diagonal_search():
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    g = raw + raw.conj().T
    diagonal = np.diag(np.geomspace(.05, .6, 8))
    for x in (diagonal, diagonal + .002 * g):
        oracle = solve_sylvester(x, x, g)
        counts = []
        for precondition in (False, True):
            f, stats = davidson_force_mpo(matrix_to_mpo(x, 3), matrix_to_mpo(g, 3),
                                          rtol=1e-7, space=12, precondition=precondition)
            solution = matrix(f)
            measured = np.linalg.norm(x @ solution + solution @ x - g) / np.linalg.norm(g)
            assert stats["status"] == "converged" and measured <= 1e-7
            np.testing.assert_allclose(stats["full_residual"], measured, atol=2e-14)
            assert np.linalg.norm(solution - oracle) / np.linalg.norm(oracle) < 1e-6
            counts.append(stats["iterations"])
        assert counts[1] < counts[0]


def test_mpo_davidson_preserves_unsolvable_kernel_residual():
    x, g = np.diag([1., 0.]), np.eye(2)
    f, stats = davidson_force_mpo(matrix_to_mpo(x, 1), matrix_to_mpo(g, 1))
    defect = g - x @ matrix(f) - matrix(f) @ x
    np.testing.assert_allclose(defect, np.diag([0., 1.]), atol=2e-14)
    assert stats["status"] == "stationary_unresolved"
    np.testing.assert_allclose(stats["residual_abs"], 1.)


def test_range_preserving_mode_eliminates_hidden_dark_block_on_singular_root():
    rng = np.random.default_rng(95)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4)))
    x = (q * np.array([.2, .8, 0., 0.])) @ q.conj().T
    raw = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
    trial = raw + raw.conj().T
    rhs = x @ trial + trial @ x
    dark = q[:, 2:]
    gauges = []
    for protected in (False, True):
        f, stats = davidson_force_mpo(matrix_to_mpo(x, 2), matrix_to_mpo(rhs, 2),
                                      rtol=1e-9, space=12, range_preserving=protected)
        assert stats["status"] == "converged"
        gauges.append(np.linalg.norm(dark.conj().T @ matrix(f) @ dark))
    assert gauges[0] > .1 and gauges[1] < 1e-10


def test_s120_uses_refined_stage_force_and_monitoring_witness():
    row = check(3, .4, .1, True)
    assert row["force_status"] == ["converged", "converged"]
    assert row["witness_force_status"] and set(row["witness_force_status"]) == {"converged"}
    assert row["witness_distances"][-1] < 1e-7 * row["witness_distances"][0]
    assert .0001 < row["cp_error"] < .003


def test_each_mpo_stage_calls_generator_on_its_own_square():
    from transition_tdvp.davidson_mpo import davidson_step_mpo
    from transition_tdvp.coherent import make_s120
    from transition_tdvp.evolution import psd_root
    model = make_s120(3)
    x = matrix_to_mpo(psd_root(model.reference(.2)), 3)
    roots, inputs = [], []
    def stage(_, value):
        roots.append(matrix(value))
    def rhs(rho):
        inputs.append(matrix(rho))
        return model.mpo_rhs(rho)
    _, history = davidson_step_mpo(x, rhs, .01, 4, before_stage=stage)
    assert len(roots) == len(inputs) == len(history["solves"]) == 2
    for a, rho in zip(roots, inputs):
        np.testing.assert_allclose(a @ a, rho, atol=2e-14)
    assert np.linalg.norm(inputs[0]-inputs[1]) > 1e-5


def test_dense_witness_uses_same_linear_preconditioner_for_each_newton_update(monkeypatch):
    from transition_tdvp.davidson import fit_witness
    def forbid(*args, **kwargs):
        raise AssertionError("Linear force or witness solver attempted spectral diagonalization")
    monkeypatch.setattr(np.linalg, "eigh", forbid)
    monkeypatch.setattr(np.linalg, "eig", forbid)
    h = np.diag([.13, .7, .9])
    x = h @ h + np.diag([.02, .03, .04])
    for enabled in (True, False):
        result, info = fit_witness(x, h, lambda a:a, rtol=1e-10, updates=5, precondition=enabled)
        assert info["status"] == "converged" and info["linear_solves"]
        assert all(step["preconditioned"] == enabled for step in info["linear_solves"])
        np.testing.assert_allclose(result @ result, x, atol=1e-10)
        if enabled:
            assert all(step["iterations"] == 1 for step in info["linear_solves"])
