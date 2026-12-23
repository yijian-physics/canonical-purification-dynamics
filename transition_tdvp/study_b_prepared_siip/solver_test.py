"""Small deterministic checks without the offline bank."""

from unittest.mock import patch
import numpy as np
import pytest
from factor_tdvp.tangent_solver import matrix_to_mpo
from ..interacting_scaling.probes.observe import digest, ref, model
from . import solver as s, driver as d


@pytest.mark.parametrize("p", [0.5, 0.5 + 1.0e-4, 0.9, *[-np.expm1(-t) for t in model.TIMES]])
def test_conversion_and_flip(p):
    u, det = d.exposure(p)
    a = d.probability(u)
    assert det == (p > 0.5)
    assert abs((1.0 - a if det else a) - p) < 1.0e-15
    if p == 0.5:
        assert u == 20 and a == 0.5


def test_local_open_block():
    rng = np.random.default_rng(54)
    a = rng.normal(size=(32, 32)) + 1j * rng.normal(size=(32, 32))
    a = a @ a.conj().T
    x = ref.root(a / np.trace(a))
    y = matrix_to_mpo(x, 5).tensors
    direct = np.einsum("ijkilk->jl", (x @ x).reshape(2, 8, 2, 2, 8, 2))
    assert np.linalg.norm(s.local_density(y, 1, 3) - direct) < 1.0e-12
    assert s.check(y, {1: d.X, 3: d.X}, 0)(y) < 1.0e-12


def test_opening_no_shortcut():
    core = np.array([1.0, 0.0, 0.0, 0.0], complex).reshape(1, 4, 1)
    y = [core.copy() for _ in range(5)]
    f = digest(y)
    op = {1: d.X, 3: d.X}
    with patch.object(s, "orbit", side_effect=AssertionError):
        path, log = s.expose(y, op, 20.0)
    assert digest(y) == f == digest(path[0][1])
    assert log["backend"] == "midpoint" and log["status"] == "complete"
    exact = np.zeros((32, 32))
    exact[0, 0] = exact[10, 10] = 2**-0.5
    z = d.matrix(path[-1][1])
    assert np.linalg.norm(z - exact) < 0.01
    assert np.linalg.norm(z - z.conj().T) < 1.0e-12
    _, direct = s.expose(y, op, 0.125, policy=s.Policy(orbit=True))
    assert direct["backend"] == "orbit"


def test_bad_input_and_no_time():
    y = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1)] * 5
    with pytest.raises(ValueError):
        s.expose(y, {0: d.X * 0.99}, 0.125)
    path, log = s.expose(y, {0: d.X}, 0.125, seconds=0.0)
    assert len(path) == 1 and log["status"] == "budget"


def test_driver_clocks_and_state_flow(monkeypatch):
    # Logical time makes it possible to distinguish the common load and
    # observer clocks from cold execution and deterministic completions.
    t = [0.0]
    y = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1)] * 5
    seen = []

    class Example:
        n, d, theta = 5, 3, 0.0
        row = dict(kind="layer", p=0.8, hash=digest(y), j=0)
        initial = y

        def __init__(self, key):
            t[0] += 100

        def measure(self, z, j, p):
            t[0] += 20
            seen.append((j, p))
            return dict(raw=0.0, radius=0.0001)

        def advance(self, j, p):
            t[0] += 5

    flip = d.flip

    def finish(x, op):
        t[0] += 3
        return flip(x, op)

    first = flip(y, {0: d.X, 2: d.X})

    def call(x, op, u, *args):
        t[0] += 7
        assert digest(x) == digest(y if min(op) == 0 else first)
        return [(0.0, x), (u, x)], dict(status="complete")

    for name, fn in dict(Small=Example, expose=call, flip=finish, now=lambda: t[0]).items():
        monkeypatch.setattr(d, name, fn)
    r = d.run("example", "stock")
    assert r["load"] == 100 and r["observer"] == 110 and r["wall"] == 20
    assert r["status"] == "complete" and len(r["records"]) == 5
    assert np.allclose(seen, [(0, 0), (0, 0.2), (0, 0.8), (2, 0.2), (2, 0.8)])
    assert abs(r["peak"] - 0.000102) < 1e-15


def test_signed_observer_rejects_opposite_branch():
    a = d.Small.__new__(d.Small)
    a.rho = np.diag([1.0] + [0.0] * 31)
    y = matrix_to_mpo(-a.rho.astype(complex), 5).tensors
    result = a.measure(y, 0, 0.0)
    assert result["defect"] < 1.0e-12
    assert abs(result["raw"] - 2.0) < 1.0e-12


def test_independent_error_ledgers():
    from .audit import signed

    x = dict(raw=0.0, radius=0.0, upper=d.GUARD, estimated=True, p=0.0, role="input", storage=1)
    y = dict(x, raw=0.003, upper=0.003 + d.GUARD, role="mix", j=2, p=0.5)
    scores = signed(17, [2], [x, y])
    assert 0.0012 < scores[0][0] < 0.0014 and 0.0042 < scores[1][0] < 0.0044
    assert signed(25, [2], [x, y]) == [(None, None)] * 2
    with pytest.raises(AssertionError):
        signed(17, [2], [x, dict(y, j=4)])
    with pytest.raises(AssertionError):
        signed(17, [2], [x, dict(y, p=0.2)])
