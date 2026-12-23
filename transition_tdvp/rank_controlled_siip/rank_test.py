"""Independent checks of the interpolant, sign, cap and local root updates."""

import numpy as np
import pytest
from scipy.linalg import expm

from ..adaptive_spatial_siip.adaptive_test import spd
from ..adaptive_spatial_siip.crossing_reference import matrix
from ..compact_siip import rank_tail, sweep_path
from ..compact_siip.sweep_path import weights
from ..dynamical_markov.model import X, Z, generator, spin
from ..loss_siip.spin import supplied


def test_dense_extension():
    nodes = np.array([0.0, 0.5, 0.75])
    for d in [0.0, 0.2, 0.5, 0.93, 1.0]:
        for degree in range(3):
            assert weights(d) @ (nodes**degree) == pytest.approx(d ** (degree + 1) / (degree + 1))
    np.testing.assert_allclose(weights(1.0), [2 / 9, 1 / 3, 4 / 9])


def small_input():
    a = spd(3)
    h = [(0.6, {0: X, 1: X}), (0.55, {1: Z, 2: X}), (-0.3, {2: Z})]
    H = sum(c * spin(3, p).toarray() for c, p in h)
    return supplied(a, 3, 4).tensors, list(generator(3, h, [])), a, H


def test_continuation_matches_signed_unitary_root():
    y, g, a, h = small_input()
    times = [0.0, 0.0013, 0.003, 0.01]
    path, stats = sweep_path.evolve(y, times, g)
    assert [t for t, _ in path] == times and len(stats["forces"]) == 3
    assert stats["status"] == "complete" and stats["cap"] == 4
    for t, z in path:
        u = expm(-1j * t * h)
        assert np.linalg.norm(matrix(z) - u @ a @ u.conj().T) < 1e-6
        assert max(b.shape[-1] for b in z) <= 4


def test_no_progress_on_timeout():
    y, g, a, _ = small_input()
    with pytest.raises(ValueError):
        sweep_path.evolve(y, [2, 2], g)
    path, stats = sweep_path.evolve(y, [0, 1], g, seconds=0)
    assert len(path) == 1 and stats["status"] == "budget"
    np.testing.assert_allclose(matrix(path[0][1]), a, atol=1e-13)


@pytest.mark.parametrize("cap,tol", [(3, 1e-5), (16, 1e-5), (12, 0.06)])
def test_tail_distance_is_signed_normalized_error(cap, tol):
    a = spd(5)
    y = supplied(a, 5, 16)
    z, d, tails, growth = rank_tail.compress(y, cap, tol, 1)
    assert len(tails) == 4 and all(t >= 0 for t in tails)
    assert growth > 0 and z.bond_dimension() <= cap
    b = matrix(z.tensors)
    np.testing.assert_allclose(b, b.conj().T, atol=1e-13)
    np.testing.assert_allclose(matrix(y.tensors), a, atol=1e-13)
    assert np.linalg.norm(b) == pytest.approx(1)
    assert d == pytest.approx(np.linalg.norm(a - b), abs=1e-12)
    assert 1 - sum(tails) == pytest.approx(np.vdot(a, b).real ** 2, abs=1e-13)


def test_guard_rejects_modified_upper_bound():
    from . import audit
    from ..compact_siip import ranked

    p = next((audit.HERE / "new").rglob("*scale_15*.json.gz"))
    r = audit.gz(p)
    spec = audit.tr.predeclared()["scale"][15]
    assert audit.check_transfer(r, spec, ranked)["passed"]
    r["rows"][-1]["upper"] = 0.0
    with pytest.raises(AssertionError):
        audit.check_transfer(r, spec, ranked)
