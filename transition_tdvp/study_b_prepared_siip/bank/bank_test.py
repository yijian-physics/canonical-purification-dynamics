"""Deterministic small bank checks. The tests require no generated NPZ files."""

import json
import numpy as np
import pytest

from ...adaptive_local_lift.natural import loss
from ...dynamical_markov.lift import Op
from ...dynamical_markov.lift_observe import exact_op
from .audit import audit
from .build import INDEX, digest, ref, dense, channel, gains, rotate, checked
from .cores import restore
from .verify import mix, conj


@pytest.mark.parametrize("j,d,p", [(0, 3, 0.5), (2, 3, 0.59), (1, 2, 0.1106)])
def test_channels(j, d, p):
    n = 5
    rng = np.random.default_rng(1968)
    z = rng.normal(size=(32, 5)) + 1j * rng.normal(size=(32, 5))
    a = (z @ z.conj().T) / np.linalg.norm(z) ** 2
    b = channel(a, n, j, d, p)
    np.testing.assert_allclose(mix(a, n, j, d, p), b, atol=1e-14)
    np.testing.assert_allclose(exact_op(a, Op("mix", j, d, p)), b, atol=1e-14)
    g = gains(a, b, n, j, d)
    _, _, direct = loss(a, b, n, {j, j + d - 1}, g["left4"], 4)
    assert abs(g["L4"] - direct) < 1e-12
    # Different angle from the reserved transfer.
    rotated = conj(a, -0.19)
    np.testing.assert_allclose(rotate(a, -0.19), rotated, atol=1e-14)
    np.testing.assert_allclose(ref.root(rotated), rotate(ref.root(a), -0.19), atol=2e-8)


def test_archive():
    assert audit(False) == (73, 193)
    assert audit(True) == (77, 202)


def test_fresh_finite_input():
    key = "s7v0.5"
    row = json.loads(INDEX.read_text())[key]
    a = ref.rho(7, 0.5, row["t"])
    b = mix(a, 7, 0, 3, 0.5)
    c = restore(key, row)
    assert np.linalg.norm(dense(c) - ref.root(b)) < 2e-7
    assert np.linalg.norm(dense(c) - ref.root(a)) > 0.1
    independent = restore(key, row)
    c[2] *= -1
    assert digest(independent) == row["hash"] != digest(c)
    assert np.linalg.norm(dense(c) - ref.root(b)) > 1.9


def test_reject_changed_input(monkeypatch, tmp_path):
    from . import build

    key = "s7v0.5"
    row = json.loads(INDEX.read_text())[key]
    y = restore(key, row)
    a = channel(ref.rho(7, 0.5, row["t"]), 7, 0, 3, 0.5)
    monkeypatch.setattr(build, "OUT", tmp_path)
    y[-1] *= -1
    np.savez(tmp_path / f"{key}.npz", rho=a, **{f"y{i}": t for i, t in enumerate(y)})
    with pytest.raises(AssertionError):
        checked(key, row)
