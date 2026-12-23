"""Independent small-block, solver, timing and sign regressions."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix
from ..compact_siip.blocks import FullCore, ProductSum, Separable, apply_mpo
from ..loss_siip.study import EXTENDED
from ..loss_siip.integrate import evolve
from ..unified_siip.solver import SolverConfig
from .model import X, Z, TC, spin, terms, generator, opening, Frozen
from .evolution import mainpath, mixed, joined
from .reference import rho, root
from .bridge import losses, optimum, siip, fitted, ENT, A


def test_nonsymmetric_liouvillian_and_velocity():
    n = 3
    rng = np.random.default_rng(331)
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    x = a @ a.conj().T
    x /= np.linalg.norm(x)
    Y = np.array([[0, -1j], [1j, 0]])
    h = [(0.27, {0: Y, 2: Z}), (0.52, {1: X})]
    l = [(0.41, {2: Y}), (0.1, {0: Z, 1: X})]
    rails = list(generator(n, h, l))
    act = ProductSum(sum(c * spin(n, p) for c, p in h), [np.sqrt(c) * spin(n, p) for c, p in l])
    rhs = act(x @ x)
    assert np.linalg.norm(rhs - apply_mpo(rails, x @ x)) < 1.0e-12
    chart = FullCore(x, lambda a: apply_mpo(rails, a))
    f, rc = chart.force(chart.x, 0.0, 8, 16, SolverConfig())
    assert np.allclose(chart.unpack(chart.x), x)
    v = chart.unpack(f)
    assert rc["converged"] and np.linalg.norm(x @ v + v @ x - rhs) < 1.0e-10
    assert np.linalg.norm(v - v.conj().T) < 1.0e-12


def test_galerkin_multiple_product_terms():
    from scipy import sparse

    # Non-orthogonal frame with independent product tests.
    a = np.diag([0.6, 0.8])
    b = np.diag([0.28, 0.96])
    ident = lambda q: q
    flip = lambda q: X @ q @ X
    model = Separable.from_product(
        [a, b], [(0.8, [flip, ident]), (0.6, [ident, flip]), (-1.4, [ident, ident])]
    )
    x = model.x
    v, _ = model.force(x, 0.0, 8, 16, SolverConfig())
    frame = [np.kron(*word) for word in model.words]
    synth = lambda c: sum(t * z for t, z in zip(frame, model.B @ c))
    y, d = synth(x), synth(v)
    assert np.linalg.norm(y - np.kron(a, b)) < 1.0e-12
    j = [
        np.sqrt(c) * sparse.csr_matrix(np.kron(*o))
        for c, o in [(0.8, [X, np.eye(2)]), (0.6, [np.eye(2), X])]
    ]
    r = ProductSum(None, j)(y @ y)
    # Restore the removed radial component before testing Galerkin residual.
    g = np.array([np.vdot(t, y @ d + d @ y - r) for t in frame])
    h = np.array([np.vdot(t, 2 * y @ y) for t in frame])
    assert np.linalg.norm(g - h * (h @ g) / (h @ h)) < 1.0e-11


def test_no_reference_needed_and_signed_answer():
    path, w = mainpath(5, 0.5, end=0.01)
    t, y, *_ = path[-1]
    assert t == 0.01 and w["forces"] >= 4
    assert max(np.linalg.norm(x - root(rho(5, 0.5, u))) for u, x, *_ in path) < 0.01
    z, work = mixed(y, 5, t)
    assert len(work) == 2
    assert np.linalg.norm(z[-1][3] - root(rho(5, 0.5, t, True))) < 0.01
    assert np.linalg.norm(z[-1][3] + root(rho(5, 0.5, t, True))) > 1.99


def test_opening_convergence_and_record_hook():
    H, L = terms(5, 0.5)
    err = []
    for h in [0.01, 0.005]:
        y = opening(5, H, L, h)
        assert np.linalg.eigvalsh(y).min() > -1.0e-12
        err.append(np.linalg.norm(y - root(rho(5, 0.5, h))))
    assert err[1] < err[0]
    f = Frozen(y, 5, H, L)
    rec = []
    states, w = evolve(f, [0.005, 0.006], EXTENDED, record=lambda *v: rec.append(v))
    assert w["steps"] == len(rec) == len(states) - 1
    assert rec[-1][2] == w["forces"]
    assert np.linalg.norm(matrix(states[-1][1]) - root(rho(5, 0.5, 0.006))) < 0.01


@pytest.mark.parametrize("V", [0.0, 0.5])
def test_independent_bridge(V):
    for t in (0.0, 0.001, TC):
        r = rho(5, V, t, True)
        y = root(r)
        ci, co, loss = losses(r, 5, 2)
        assert abs(ci - co - loss) < 1.0e-10
        d = optimum(y, 5, 2, True)
        if t == TC:
            assert abs(loss - ENT) < 1.0e-11 and abs(d - np.sqrt(2 - 2 * np.sqrt(1 - A))) < 1.0e-9
        if t == 0.001:
            assert abs(loss - 0.00071107) < 1.0e-7
            assert d > 0.01 and fitted(y, y, 5, 3, 1)["error"] < 0.01
        if t == 0.0:
            assert d < 1.0e-7 and abs(loss) < 1.0e-12
        costs, rows = siip(y, y, 5, 0.001)
        assert rows[-1]["u"] == 0.125 and costs["forces"] > 0
        assert costs["peak"] < 0.01


def test_joined_without_orthogonal_branches():
    y = np.diag([0.6, 0.8])
    u = spin(1, {0: X})
    states, words, w = joined(y, y, u, u)
    assert abs(np.vdot(words[0][0], words[1][0]) - 0.96) < 1.0e-12
    assert w["steps"] > 0 and states[-1][0] == 0.125
    assert not np.allclose(states[-1][1], np.sqrt([1 - A, A]), atol=1.0e-3)
def test_unrestricted_bridge_unitary():
    """Offline Procrustes on all ten paired sites, rank two in the doubled space."""
    from ..local_lift_comparison import core
    from .bridge import WEIGHTS
    left, right = spin(5, {4: X}), spin(5, {0: X})
    z = root(rho(5, .5, TC, True))
    before = np.kron(z, z).reshape(-1, 1)
    target = (WEIGHTS[0] * before + WEIGHTS[1] *
              np.kron(left @ z @ left.T, right @ z @ right.T).reshape(-1, 1))
    gate = core.fit_unfolded(before, target)
    assert np.linalg.norm(gate.act(before[None])[0] - target) < 1.e-9


def test_real_root_gains_imaginary_coherences():
    y = np.diag([.8, .6])
    a = FullCore(y, ProductSum(spin(1, {0: X}), []))
    v, _ = a.force(a.x, 0., 8, 16, SolverConfig())
    assert np.linalg.norm(a.unpack(v) + 1j*(X@y-y@X)) < 1.e-12
