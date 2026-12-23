"""Independent small-matrix checks of the large-bank reductions."""

import numpy as np

from ...interacting_scaling.probes.observe import exact_op, lift, ref
from ...interacting_scaling.probes.observe import loss as full_loss
from . import TC, basis, certificate, core, geometry, reflection, tail


def dense(y):
    z = np.ones((1, 1))
    for c in y:
        z = (z @ c.reshape(len(c), -1)).reshape(-1, c.shape[-1])
    return z.reshape((10,) * len(y))


def test_taylor_basis():
    for v in [0.5, 1.4]:
        t = TC + 0.001
        y, info = core.taylor(3, v, t)
        assert info["density_rad"] < 1.0e-14
        x = ref.rho(7, v, t)
        for p in [0.0, 0.5, -np.expm1(-t), 0.17]:
            a = exact_op(x, lift.Op("mix", 0, 3, 0.5))
            a = exact_op(a, lift.Op("mix", 2, 3, p))
            z = basis.bath(y, [0.5, p, 0.0])
            q, r = core.reference(z, info["density_rad"], tol=1.0e-7)
            h = geometry.marginal(q, 0, 7)
            assert np.linalg.norm(h - ref.root(a)) < r["radius"] + 2e-7
            assert abs(np.linalg.norm(h) - 1) < 1.0e-11


def test_gain():
    t = TC
    v = 0.5
    y, info = core.taylor(4, v, t)
    z = basis.bath(y, [0.5, 0.0, 0.0, 0.0])
    w = basis.bath(y, [0.5, 0.5, 0.0, 0.0])
    g = geometry.gains(z, info["density_rad"], 1, 0.5, core.blocks(w)[1] - core.blocks(z)[1])
    x = exact_op(ref.rho(9, v, t), lift.Op("mix", 0, 3, 0.5))
    a = exact_op(x, lift.Op("mix", 2, 3, 0.5))
    for i in [4, 6, 8]:
        loss = full_loss(x, a, 9, {2, 4}, g[f"left{i}"], i)[2]
        assert abs(loss - g[f"L{i}"]) < g[f"e{i}"]


def test_differential_bound():
    for v in [0.5, 1.4]:
        m = 3
        t = 0.20
        y = [tail.VAC] * m

        def physical(a):
            return dense([tail.Q @ g for g in a])

        assert (
            np.linalg.norm(physical(tail.apply(y, v, 1.0)) - basis._step(m, v)(physical(y)))
            < 1.0e-12
        )
        a, err, rows = tail.advance(y, t, v, 1.0e-11, 6)
        assert 0 < err < 1
        assert np.linalg.norm(physical(a) - basis.density(m, t, v)) < err
        assert np.isclose(sum(i + j for i, j, *_ in rows) + rows[-1][2], err)


def test_twirl_and_sector():
    y, _ = core.taylor(3, 0.5, TC)
    z = basis.bath(y, [0.5, 0.5, 0.0])
    c = basis.to_tt(y, 1.0e-14)
    x = basis.to_tt(basis.principal(z), 1.0e-14)
    from itertools import product

    rows = np.array(
        [
            certificate.compare(c, x, r)
            for r in product(certificate.MIXED, certificate.MIXED, certificate.REST)
        ]
    )
    assert rows[:, 0].sum() == 64
    assert rows[:, 2].sum() < 1e-24
    assert abs(rows[:, 3].sum() - 1) < 1.0e-12
    assert abs(rows[:, 5].sum() - 1) < 1.0e-12


def test_reversal_projection():
    # Test the projected matrix, including both column and row conventions.
    y, _ = core.taylor(4, 1.4, TC)
    c = basis.to_tt(y, 1.0e-14)
    full = certificate.sector(c, [certificate.REST[0]] * 4)
    a = np.arange(81)
    b = a.reshape((3,) * 4).T.ravel()
    for sign in [-1, 1]:
        keep = a < b if sign < 0 else a <= b
        x = np.eye(81)[:, a[keep]] + sign * np.eye(81)[:, b[keep]]
        x /= np.linalg.norm(x, axis=0)
        assert np.linalg.norm(reflection.parity(c, sign) - x.T @ full @ x) < 1.0e-12


def test_complement_before_deterministic_map(monkeypatch):
    import sys

    from . import guess, probability, target

    v = 0.5
    t = TC + 0.001
    p = probability(t)
    rho = ref.rho(7, v, t)
    a = exact_op(rho, lift.Op("mix", 0, 3, p))
    b = exact_op(a, lift.Op("mix", 2, 3, p))
    data, _ = core.taylor(3, v, t)
    trial, info = core.reference(basis.bath(data, [p, p, 0.0]), 0.0, tol=1.0e-7)

    def endpoint(n, V, T, done):
        assert (n, V, T, done) == (7, v, t, 2)
        return [x.copy() for x in trial], info["radius"]

    monkeypatch.setattr(sys.modules[target.__module__], "sample", endpoint)
    x, epsilon = target(7, v, t, 1, 1.0 - p)
    direct = exact_op(a, lift.Op("mix", 2, 3, 1.0 - p))
    assert np.linalg.norm(geometry.marginal(x, 0, 7) - ref.root(direct)) < epsilon + 2.0e-7
    monkeypatch.setattr(guess, "sample", endpoint)
    monkeypatch.setattr(guess, "record", lambda *args: {"p": p})
    z, ze = guess.target(7, v, t, 1, 1.0 - p + 2e-16)
    assert ze == epsilon and all(np.array_equal(i, j) for i, j in zip(x, z))
    assert np.linalg.norm(geometry.marginal(trial, 0, 7) - ref.root(b)) < epsilon + 2.0e-7


def test_negative_candidate():
    y, _ = core.taylor(3, 0.5, TC)
    a = basis.to_tt(y, 1.0e-14)
    x = basis.to_tt(-basis.principal(y), 1.0e-14)
    totals = sum(
        certificate.compare(a, x, sites)[2]
        for sites in certificate.product(*([certificate.REST] * 3))
    )
    assert abs(totals - 4.0) < 1.0e-12
