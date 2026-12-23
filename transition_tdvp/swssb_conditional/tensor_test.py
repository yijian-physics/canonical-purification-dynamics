"""Verify the signed root directly in physical site order at every substep."""

import itertools
import numpy as np
import pytest

from .lift import apply_rotations, rotations, event
from .tensor import ConditionalRing


def _reference(x, j, left, right, alpha, h):
    n = x.size.bit_length() - 1
    src = [(j + k) % n for k in range(-1 - left, 2 + right)]
    perm = src + [i for i in range(n) if i not in src]
    mat = x.reshape([2] * n).transpose(perm).reshape(2 ** len(src), -1)
    p = np.sum(mat**2, axis=1)
    u = rotations(p, event(alpha, h), left, right)
    return (
        apply_rotations(mat[None], u, left, right)
        .reshape([2] * n)
        .transpose(np.argsort(perm))
        .ravel()
    )


@pytest.mark.parametrize(
    "layout,prep",
    itertools.product(("folded", "natural", "moving"), ("uniform", "pairs")),
)
def test_sweep_matches_dense_including_periodic_gates_and_rank_opening(layout, prep):
    n = 8
    state = ConditionalRing(n, 16, prep, layout)
    indices = np.arange(1 << n)
    if prep == "uniform":
        allowed = np.array([bin(i).count("1") % 2 for i in indices], bool)
    else:
        allowed = np.array(
            [all(((i >> k) & 3) in (0, 3) for k in (0, 2, 4, 6)) for i in indices]
        )
    x = allowed.astype(float) / np.sqrt(allowed.sum())
    np.testing.assert_allclose(state.dense(), x, atol=1e-14)
    for j in [0, 1, 3, 4, 7, 6, 4, 1, 0]:
        state.update(j, 0.13, 0.44, (1, 2))
        x = _reference(x, j, 1, 2, 0.44, 0.13)
        np.testing.assert_allclose(x, state.dense(), atol=5e-11)
    assert state.gate_cut + state.seam_cut < 1e-22


@pytest.mark.parametrize("prep,q", [("uniform", 1), ("pairs", 0)])
def test_truncation_preserves_global_charge_and_normalization(prep, q):
    ring = ConditionalRing(10, 4, prep, "moving")
    ring.step(0.05, 0.7, 1)
    x = ring.dense()
    mask = [bin(i).count("1") % 2 != q for i in range(len(x))]
    assert np.linalg.norm(x[mask]) == 0
    assert abs(x @ x - 1) < 1e-13
    assert ring.gate_cut > 0 and ring.seam_cut > 0 and ring.bond_dimension() <= 4


def test_active_endpoint_is_stationary_for_uniform_but_moves_pairs():
    a = ConditionalRing(8, 16, "uniform")
    b = ConditionalRing(8, 16, "pairs")
    for state in (a, b):
        x = state.dense()
        state.step(1, 0.125, 1)
        if state is a:
            assert np.linalg.norm(x - state.dense()) < 1e-13
            assert state.identities == state.gates
        else:
            assert np.linalg.norm(x - state.dense()) > 0.1


@pytest.mark.parametrize("layout", ("natural", "folded", "moving"))
def test_balanced_marginals_preserve_root_and_charge_basis(layout):
    state = ConditionalRing(10, 8, "pairs", layout)
    state.step(0.44, 0.125, 1)
    root = state.dense()
    order = state.order
    for start, width in ((3, 1), (0, 6), (8, 5), (-1, 4), (7, 10)):
        sites = [(j + start) % 10 for j in range(width)]
        axes = sites + [j for j in range(10) if j not in sites]
        direct = (
            root.reshape((2,) * 10).transpose(axes).reshape(2**width, -1) ** 2
        ).sum(axis=1)
        np.testing.assert_allclose(state.marginal(start, width), direct, atol=8e-15)
    assert state.order == order
    np.testing.assert_allclose(state.dense(), root, atol=4e-15)


def test_split_recovers_finite_sector_lapack_nonconvergence(monkeypatch):
    from .tensor import _charge_split

    state = ConditionalRing(6, 8, "pairs", "natural")
    block = state._block(0, 6)

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("simulated finite SVD failure")

    monkeypatch.setattr(np.linalg, "svd", fail)
    u, rest, _, drop = _charge_split(block, state.q[0], state.q[-1], 8)
    np.testing.assert_allclose(
        (u @ rest.reshape(len(rest), -1)).reshape(block.shape), block, atol=1e-14
    )
    assert drop < 1e-26


def test_minimum_cuts_match_exhaustive_dynamic_programming():
    from .tensor import _minimum_cuts

    for n, left, right in ((7, 1, 0), (8, 1, 2), (12, 3, 1)):
        width = left + 3 + right
        centers = (*range(n), *reversed(range(n)))
        costs = {0: (0, 0)}

        def addition(prev, a, b):
            d = abs(a - b)
            return prev[0] + min(d, n - d), prev[1] + int(d != 0)

        for j in centers:
            costs = {
                c: min(addition(prev, s, c) for s, prev in costs.items())
                for c in range(n)
                if (j - 1 - left - c) % n + width <= n
            }
        best = min(costs.values())
        actual = (0, 0)
        c = 0
        for j, b in zip(centers, _minimum_cuts(n, left, right, 0)):
            assert (j - 1 - left - b) % n + width <= n
            actual = addition(actual, c, b)
            c = b
        assert actual == best


def test_minimum_transport_preserves_untruncated_trajectory():
    n = 8
    fixed = ConditionalRing(n, 16, "pairs", "contracted")
    optimized = ConditionalRing(n, 16, "pairs", "contracted", seam_policy="minimum")
    for _ in range(2):
        fixed.step(0.05, 0.25, 2)
        optimized.step(0.05, 0.25, 2)
    assert optimized.swaps < fixed.swaps
    np.testing.assert_allclose(optimized.dense(), fixed.dense(), atol=6e-13)
