"""Model adapters are distinct from the local solver and checked independently."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ...compact_siip.blocks import apply_mpo
from ...adaptive_spatial_siip import transfer, transfer_runs as tr
from ...adaptive_spatial_siip.transfer_scale import Case, export_pair
from ...local_lift_comparison import core
from ...cmi_loss_lift.s120 import reduced
from . import channels, observer, run


def evolve_dense(c, rho, h):
    n = c.n
    for t in channels.sequence(c, h):
        swaps, op = channels.route(n, t)
        if swaps:
            sh = (2,) * (2 * n)
            axes = [(i - 2) % n + j for j in (0, n) for i in range(n)]
            a = rho.reshape(sh).transpose(axes).reshape(rho.shape)
            b = op.apply(a, 0)
            rho = b.reshape(sh).transpose(np.argsort(axes)).reshape(rho.shape)
        else:
            rho = op.apply(rho, 0)
    return rho


@pytest.mark.parametrize(
    "family,gamma", [("SWSSB", 0), ("S120", 0), ("S120", 1), ("pump", 0), ("pump", 1)]
)
def test_derivative_matches_reviewed_physical_generator(family, gamma):
    n = 5
    rng = np.random.default_rng(712)
    a = rng.normal(size=(2**n, 7)) + 1j * rng.normal(size=(2**n, 7))
    rho = a @ a.conj().T / np.linalg.norm(a) ** 2
    h = 1.0e-5
    c = Case(family, n, "test", 0, 1, gamma)
    rhs = apply_mpo(transfer.physical_generator(family, n, gamma), rho)
    diff = lambda s: (evolve_dense(c, rho, s) - rho) / s
    np.testing.assert_allclose(2 * diff(h / 2) - diff(h), rhs, rtol=0, atol=2.0e-8)


@pytest.mark.parametrize("j", [4, 5])
def test_paired_seam_route_is_inverse(j):
    n = 6
    rng = np.random.default_rng(123)
    y = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
    y /= np.linalg.norm(y)
    x = matrix_to_mpo(y, n, 64)
    swaps, local = channels.route(n, channels.Term("triple", j, 3, 1.0, 0.01))
    assert local.j == j - 4
    for k in swaps:
        core.apply(x, k, 2, channels.PairedSwap(), 64)
    axes = [(i - 2) % n + b for b in (0, n) for i in range(n)]
    np.testing.assert_allclose(
        matrix(x), y.reshape((2,) * 12).transpose(axes).reshape(64, 64), atol=1e-13
    )
    for k in reversed(swaps):
        core.apply(x, k, 2, channels.PairedSwap(), 64)
    np.testing.assert_allclose(matrix(x), y, atol=1.0e-13)


def test_signed_parity_inside_fit_and_trace_of_exterior():
    rng = np.random.default_rng(912)
    f = rng.normal(size=(64, 3)) + 1j * rng.normal(size=(64, 3))
    rho = f @ f.conj().T / np.linalg.norm(f) ** 2
    t = channels.Term("gain", 3, 2, 2.0, 0.27)
    m = reduced(rho, 6, [2, 3, 4, 5])
    expected = reduced(t.apply(rho, 0), 6, [2, 3, 4, 5])
    np.testing.assert_allclose(t.apply(m, 2), expected, atol=1.0e-15)
    unsigned = sum(
        np.kron(np.eye(2), a) @ m @ np.kron(np.eye(2), a).T
        for a in [np.kron(k, np.eye(2)) for k in channels.pump.kraus(2, 2.0, 0.27)]
    )
    assert np.linalg.norm(unsigned - expected) > 1.0e-3


def test_direct_and_gaussian_prefix_observers_are_consistent():
    c = tr.direct_grid()[5]
    z = observer.Prefix(c)
    for t in channels.sequence(c, 0.125):
        z.advance(t)
        q, r = export_pair(z.q, 64)
        # Squaring removes the square-root noise from the unoccupied mode.
        y = matrix(q)
        assert np.linalg.norm(y @ y - z.rho) < 2 * r + 1.0e-11
        assert np.linalg.norm(y - observer.root(z.rho)) < r + 1.0e-7


@pytest.mark.parametrize("case", tr.direct_grid())
def test_dense_prefix(case):
    n = case.n
    z = observer.Prefix(case)
    goal = tr.legacy.reference(case.family, case.prep, [case.t0])[0]
    rho = goal @ goal
    for term in channels.sequence(case, 0.01):
        swaps, local = channels.route(n, term)
        order = (np.arange(n) - 2) % n if swaps else np.arange(n)
        axes = [i + j for j in (0, n) for i in order]
        sh = (2,) * (2 * n)
        a = rho.reshape(sh).transpose(axes).reshape(rho.shape)
        rho = local.apply(a, 0).reshape(sh).transpose(np.argsort(axes)).reshape(rho.shape)
        z.advance(term)
        y = matrix_to_mpo(observer.root(rho), n, 64)
        assert z.score(y.tensors)[0] < 1e-6


def test_guards_and_sign():
    rows = [dict(error=0.009999), dict(error=0.009999, radius=0.001), dict(error=0.010003)]
    run.classify(rows)
    assert [r["result"] for r in rows] == ["inconclusive", "inconclusive", "loss"]
    c = tr.direct_grid()[0]
    y = tr.initial(c.family, c.prep)[0]
    y[0] = -y[0]
    assert observer.Prefix(c).score(y)[0] == pytest.approx(2.0)


def test_audit_rejects_hidden_global_probe_and_bad_score():
    from . import audit

    p = audit.DATA / "revised/direct_03.json.gz"
    d = audit.previous.gz(p)
    case = tr.direct_grid()[3]
    clocks = tr.predeclared()["direct"][3]["clocks"]
    assert audit.lift(d, case, clocks, "revised")["outcome"] == "loss"
    d["history"][0]["queries"].append(dict(d["history"][0]["queries"][0], off=0, r=6))
    with pytest.raises(AssertionError):
        audit.lift(d, case, clocks, "revised")
    d["history"][0]["queries"].pop()
    d["prefix"][-1]["upper"] = 0
    with pytest.raises(AssertionError):
        audit.lift(d, case, clocks, "revised")
