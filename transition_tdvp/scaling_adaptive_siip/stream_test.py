"""Projection tests on unsymmetrized complex generators and independent frames."""

import numpy as np
import pytest

from ..compact_siip import adaptive as base, site, source, stream
from .stream_bench import sample_old, selected


def data(n, seed=724):
    rng = np.random.default_rng(seed)
    d = [min(4**j, 8, 4 ** (n - j)) for j in range(n + 1)]
    g = [1] + [4] * (n - 1) + [1]

    def tensors(ranks):
        return [rng.normal(size=(l, 4, r)) / np.sqrt(4 * l) for l, r in zip(ranks, ranks[1:])]

    x = base.tt(site.physical(tensors(d)))
    y = base.tt(site.physical(tensors([min(5, r) for r in d])))
    w = []
    for l, r in zip(g, g[1:]):
        shape = (l, 4, 4, r)
        w.append((rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(8 * l))
    return x, y, source.FactorizedSource(w)


@pytest.mark.parametrize("n", [2, 5, 11])
def test_stream_general_matches_both_frames(n):
    x, y, s = data(n)
    for z in (base.make_space(x), base.make_space(y)):
        original = s(x, z)
        np.testing.assert_allclose(stream.project(x, z, s), original, atol=1.0e-14, rtol=2.0e-12)
        if n > 5:
            sample = sample_old(x, z, s.cores)
            offsets = z.frame.offsets
            np.testing.assert_allclose(
                sample,
                np.concatenate([original[offsets[j] : offsets[j + 1]] for j in selected(n)]),
                atol=1.0e-14,
                rtol=2.0e-12,
            )


def test_sliced_tiles_and_recomputed_suffixes():
    x, _, s = data(16)
    z = base.make_space(x)
    info = {}
    visits = []
    expected = s(x, z)
    for k in (1, 2):
        actual = stream.project(x, z, s, info, limit=30_000, check=lambda: visits.append(None))
        assert info["stream_calls"] == k
        assert 0 < info["stream_cache"] < info["stream_peak"] <= 30_000
        assert info["stream_recompute"] > 0 and info["stream_slices"] > len(visits)
        assert len(visits) == k * (2 * x.n - 3) + info["stream_recompute"]
        assert np.linalg.norm(actual - expected) < np.linalg.norm(expected) * 2.0e-12


def test_reject_budget_before_wide_tile(monkeypatch):
    x, _, s = data(9)
    z = base.make_space(x)

    def forbidden(*args, **kwargs):
        raise AssertionError("allocation occurred before limit check")

    monkeypatch.setattr(stream._Arm, "pack", forbidden)
    with pytest.raises(ArithmeticError, match="source workspace limit"):
        stream.project(x, z, s, limit=20)
    with pytest.raises(ValueError):
        stream.project(x, z, data(10)[2])


def test_slab_partition_uneven_bonds():
    rng = np.random.default_rng(348)

    def rand(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    a, w, prefix = rand((5, 4, 7)), rand((3, 4, 4, 6)), rand((4, 3, 5, 5))
    arm = stream._Arm(a, w, len(prefix))
    arm.pack()
    work = np.empty(arm.pool * 6, complex)
    parts = [
        arm.tile(prefix, start, k, work).reshape(4, 4, 6, 7, k).copy()
        for start, k in ((0, 3), (3, 3), (6, 1))
    ]
    np.testing.assert_allclose(
        np.concatenate(parts, axis=4), source.squared_tile(prefix, a, w), atol=2.0e-12, rtol=2.0e-13
    )
