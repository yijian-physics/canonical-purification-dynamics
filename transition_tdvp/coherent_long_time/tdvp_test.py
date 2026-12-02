import numpy as np
from scipy.linalg import hadamard
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from transition_tdvp.coherent import make_s120, spin_interval_xbasis
from transition_tdvp.coherent_long_time.tdvp import (
    channel,
    generator,
    sign,
    initial,
    velocity,
    Run,
    drive,
    true_scaled_gap,
    open_root,
)
from transition_tdvp.coherent_long_time.tdvp_run import score


def test_schur_physical_channel_on_arbitrary_signed_operator():
    n = 3
    m = make_s120(n)
    U = hadamard(2**n) / np.sqrt(2**n)
    rng = np.random.default_rng(63)
    a = rng.normal(size=(2**n, 2**n))
    a = a + a.T
    x = matrix_to_mpo(a, n)
    r = U @ m.rhs(U @ a @ U) @ U
    np.testing.assert_allclose(matrix(generator(x)), r, atol=2e-13)
    # Evolve the same non-vacuum matrix with independent dense jump action.
    exact = U @ a @ U
    term = exact.copy()
    for k in range(1, 50):
        term = 0.091 / k * m.rhs(term)
        exact += term
    np.testing.assert_allclose(matrix(channel(x, 0.091)), U @ exact @ U, atol=1e-12)
    np.testing.assert_allclose(
        matrix(channel(initial(n), 0.37)), spin_interval_xbasis(n, 0.37), atol=4e-15
    )


def test_gap_source_and_forward_error_at_full_frame():
    from scipy.linalg import solve_sylvester

    n = 4
    x, op = open_root(n, 1.2, 16, 24)
    a = matrix(x)
    assert 0 < op["lower"] <= np.sqrt(2**n) * np.linalg.eigvalsh(a)[0] + 1e-11
    k, data = velocity(x, 0.02, 24, 1e-10)
    b = matrix(generator(matrix_to_mpo(a @ a, n)))
    exact = solve_sylvester(a, a, b)
    exact -= np.vdot(a, exact).real * a
    assert np.linalg.norm(matrix(k) - exact) < 3e-9
    assert true_scaled_gap(n, 1.2) <= np.sqrt(
        2**n * np.linalg.eigvalsh(spin_interval_xbasis(n, 1.2))[0]
    )


def test_controller_matches_reference_only_after_commit_and_encloses_path(monkeypatch):
    from transition_tdvp import coherent
    from transition_tdvp.spcg_galerkin_scaling import projected_solver as system

    def denied(*args, **kwargs):
        raise AssertionError("native solver accessed dense state or observer")

    with monkeypatch.context() as m:
        m.setattr(system, "columns", denied)
        m.setattr(system, "matrix", denied)
        m.setattr(coherent, "spin_interval_xbasis", denied)
        xs = []
        rows = []
        drive(Run(4, 1.0, 1.4, 4, 12, 0.1), rows.append, lambda t, x: xs.append((t, x)))
    assert rows[-1]["kind"] == "completed"
    checks = [r for r in rows if r["kind"] in ("opening", "accepted")]
    for (t, x), r in zip(xs, checks):
        actual = score(4, t, x)
        assert actual["cp"] <= r["cp_bound"] + 2e-12
        assert actual["neg"] < 1e-13


def test_storage_sign_rejects_signed_root_with_identical_square():
    bad = np.diag([-0.5, 0.5, 0.5, 0.5])
    x = matrix_to_mpo(bad, 2)
    assert sign(x, 8) <= 0


def test_pauli_gap_at_different_block_lengths_on_signed_states():
    from transition_tdvp.coherent_long_time.tdvp import pauli_gap

    rng = np.random.default_rng(97)
    for n in (2, 3, 4):
        d = 2**n
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        a = (a + a.conj().T) / 2
        a += 2 * np.eye(d)
        a /= np.linalg.norm(a)
        x = matrix_to_mpo(a, n)
        for b in (1, 2, 3):
            assert pauli_gap(x, b) <= np.sqrt(d) * np.linalg.eigvalsh(a)[0] + 2e-12


def test_damped_ledger_and_all_future_stationary_tail():
    from transition_tdvp.coherent_long_time.tdvp_tail import final_receipt

    n = 4
    t = 0.9
    x, opening = open_root(n, t, 8, 16)
    rec = final_receipt(x, t, opening["seed_scaled_density"], opening["lower"])
    assert score(n, t, x)["cp"] <= rec["endpoint_cp_upper"] + 1e-13
    for later in (t, t + 0.4, t + 2):
        ev = np.linalg.eigvalsh(spin_interval_xbasis(n, later))
        observed = np.linalg.norm(np.sqrt(np.maximum(0, ev)) - 1 / np.sqrt(2**n))
        assert (
            observed <= rec["stationary_from_here"] * np.exp(-4 * (later - t)) + 1e-13
        )
