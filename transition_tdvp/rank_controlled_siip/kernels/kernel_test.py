"""Signed, unrestricted tangent tests for the triangular contractions."""

import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix
from ...compact_siip import adaptive, real_action
from ...compact_siip.sweep_action import SweepAction
from ...loss_siip.pump import OneSpace
from ...projected import _COORDS
from ...pump_scaling.kernels import sylvester_action


from ...adaptive_spatial_siip.adaptive_test import spd
from ...loss_siip.spin import supplied
from ...compact_siip import scaling, sweep_tiles, sweep_solve
from ...pump_scaling.kernels import make_space
from ...unified_siip.solver import SolverConfig
from . import pinched


def example(ranks):
    rng = np.random.default_rng(894)
    x = adaptive.tt(
        [
            np.einsum("ps,apb->asb", _COORDS, rng.standard_normal((l, 4, r)) / np.sqrt(4 * r))
            for l, r in zip(ranks, ranks[1:])
        ]
    )
    return x, rng


@pytest.mark.parametrize("space", [OneSpace, adaptive.make_space])
@pytest.mark.parametrize("ranks", [[1, 1], [1, 3, 1], [1, 4, 6, 2, 4, 1]])
def test_signed_action(space, ranks):
    x, rng = example(ranks)
    z = space(x)
    v, u = rng.standard_normal((2, z.dimension))
    a = SweepAction(z, x)
    old = sylvester_action(z, x)
    np.testing.assert_allclose(a(0.3 * v - 0.7 * u), 0.3 * a(v) - 0.7 * a(u), atol=1e-13)
    np.testing.assert_allclose(a(v), old(v), atol=1e-13)
    np.testing.assert_allclose(a(v) @ u, v @ a(u), atol=1e-12)
    # Independent physical matrix product and projection at a small size.
    y = matrix(x)
    f = matrix(z.decode(v))
    lhs = matrix(z.decode(u))
    np.testing.assert_allclose(a(v) @ u, np.vdot(lhs, y @ f + f @ y), atol=1e-12)
    rounded, cut = a.finish(v, 256)
    np.testing.assert_allclose(matrix(rounded), f, atol=1e-12)
    assert cut["force_cut_norm"] < 1e-11


def test_streaming_and_closed_fallbacks():
    x, rng = example([1, 4, 7, 7, 7, 7, 4, 1])
    z = adaptive.make_space(x)
    v = rng.standard_normal(z.dimension)
    old = real_action.RealAction(z, x)
    m = SweepAction(z, x)
    required = sum(a.nbytes for seq in (m.e, m.g, m.l, m.r, m.w, m.q) for a in seq if a is not None)
    streamed = SweepAction(z, x, workspace=1400, cache_mib=required / 2**20)
    assert streamed.scratch_bytes <= 1400 * 16
    assert streamed.cache_bytes == required
    assert any(k < q for k, (q, _) in zip(streamed.width, z.frame.shapes))
    np.testing.assert_allclose(streamed(v), old(v), atol=1e-13)
    with pytest.raises(ArithmeticError, match="workspace"):
        SweepAction(z, x, workspace=20)
    with pytest.raises(ArithmeticError, match="cache"):
        SweepAction(z, x, cache_mib=0)


@pytest.mark.parametrize("space", [OneSpace, adaptive.make_space])
def test_independent_real_rails(space):
    x, rng = example([1, 3, 6, 4, 1])
    z = space(x)
    v = rng.standard_normal(z.dimension)
    ops = [np.eye(4).reshape(1, 4, 4, 1) for _ in x.tensors]
    a = SweepAction(z, x, left_ops=ops)
    np.testing.assert_allclose(a(v), 2 * v, atol=1e-13)
    with pytest.raises(ValueError):
        SweepAction(z, x, left_ops=ops[1:])


@pytest.mark.parametrize("signed", [False, True])
def test_pinch_and_direct_solve(signed):
    h = spd(3)
    if signed:
        h = h - 0.5 * np.max(np.linalg.eigvalsh(h)) * np.eye(8)
    x = supplied(h, 3, 4)
    z = make_space(x)
    a = scaling.Tiled(z, x)
    basis = np.stack([matrix(z.decode(v)) for v in np.eye(z.dimension)])
    op = (matrix(x) @ basis + basis @ matrix(x)).reshape(z.dimension, -1)
    k = (basis.reshape(z.dimension, -1).conj() @ op.T).real
    rng = np.random.default_rng(8321)
    b = rng.normal(size=z.dimension)
    p = sweep_solve.Pinch(a)
    v = rng.normal(size=z.dimension)
    assert v @ p(v) > 0 and np.isclose(v @ p(b), b @ p(v))
    for solver in (sweep_tiles.solve, pinched.solve):
        q, log = solver(a, b, SolverConfig(iterations=120, rtol=1e-10))
        assert np.linalg.norm(k @ q - b) < 1e-8 and log["converged"]
        assert np.linalg.norm(q - np.linalg.solve(k, b)) < 1e-7


@pytest.mark.parametrize("n,cap,usable", [(4, 4, True), (5, 7, True), (6, 8, False), (7, 19, True)])
def test_tile_action(n, cap, usable):
    x = supplied(spd(n), n, cap)
    z = make_space(x)
    a = scaling.Tiled(z, x)
    assert sweep_tiles.fits(a) == usable
    b = np.random.default_rng(943).normal(size=z.dimension)
    if usable:
        p = sweep_tiles.Pivot(a)
        assert np.linalg.norm(p.read(p.lift(b)) - b) < 1e-10
        assert np.linalg.norm(p(p.lift(b)) - p.lift(a(b))) < 1e-10
    q, log = sweep_tiles.solve(a, b, SolverConfig(iterations=5))
    assert log["tiles_used"] == usable
    assert log["residual"] == pytest.approx(np.linalg.norm(a(q) - b))


@pytest.mark.parametrize("n", [3, 4])
def test_rotated_rank_deficient(n):
    rng = np.random.default_rng(372)
    y = np.ones((1, 1))
    for _ in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        y = np.kron(y, np.outer(q[:, 0], q[:, 0].conj()))
    assert np.linalg.norm(y.imag) > 0.1 and np.linalg.matrix_rank(y) == 1
    x = supplied(y, n, 1)
    z = make_space(x)
    basis = np.stack([matrix(z.decode(v)) for v in np.eye(z.dimension)])
    flat = basis.reshape(z.dimension, -1)
    gram = (flat.conj() @ (basis @ y + y @ basis).reshape(z.dimension, -1).T).real
    assert np.linalg.matrix_rank(gram) < z.dimension
    a = scaling.Tiled(z, x)
    v = rng.normal(size=z.dimension)
    for action in [a, SweepAction(z, x), real_action.RealAction(z, x)]:
        np.testing.assert_allclose(action(v), gram @ v, atol=1e-12)
    cfg = SolverConfig(iterations=48, rtol=1e-9)
    b = gram @ v
    w, stats = pinched.solve(a, b, cfg)
    assert np.linalg.norm(gram @ w - b) < 1e-8 and stats["converged"]
    w, stats = pinched.solve(a, np.zeros_like(b), cfg)
    assert np.all(w == 0) and stats["iterations"] == 0
    # Inconsistent pure null input must be reported by its true residual.
    u = np.linalg.eigh(gram)[1][:, 0]
    w, stats = pinched.solve(a, u, cfg)
    assert not stats["converged"] and stats["relative_residual"] > 0.9
