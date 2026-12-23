"""Dense checks independent of trajectory scores."""

import numpy as np
import pytest
from . import campaign as sim
from .audit import verify


@pytest.mark.parametrize("prob", [0.0, 0.05, 0.5, 0.8])
def test_bath_order_exposure(prob):
    n = 5
    rng = np.random.default_rng(187)
    x = rng.standard_normal((2**n, 3)) + 1j * rng.standard_normal((2**n, 3))
    a = x @ x.conj().T / np.linalg.norm(x) ** 2
    b = a
    for j in range(0, n - 1, 2):
        F = sim.model.spin(n, sim.channel(n, j, 3)).toarray()
        if prob > 0.5:
            b = F @ b @ F.conj().T
        u = 9.0 if prob == 0.5 else -0.5 * np.log1p(-2 * min(prob, 1 - prob))
        p = -0.5 * np.expm1(-2 * u)
        b = (1 - p) * b + p * (F @ b @ F.conj().T)
    diff = np.linalg.norm(b - sim.ref.bath_layer(a, prob))
    if prob == 0.5:
        assert 0 < diff < 2e-8
    else:
        assert diff < 1e-12


def test_shared_sign():
    n = 5
    run = sim.local.Adaptive(n)
    run.y.tensors[0] = -run.y.tensors[0]
    signed = sim.matrix(run.y.tensors)
    a = sim.ref.rho(n, 0.0, 0.0)
    row, b, z = sim.lift_step(run, sim.mix(1, 2, sim.Q), a, a, 0, signed @ signed.conj().T)
    verify(row, n)
    # A correct density still gives a wrong signed root on both references.
    assert row["incremental"] > 1.99 and row["error"] > 1.99
    assert np.linalg.norm(z @ z - b) < 1e-12
    assert row["loss4"] < 1e-10 and row["best4"] < 1e-8


def test_selected_optimum_and_entropy():
    n = 5
    op = sim.mix(1, 2, sim.Q)
    a = sim.ref.bath_layer(sim.ref.rho(n, 4.0, 0.5), 0.3)
    b = sim.exact_op(a, op)
    x, z = map(sim.ref.root, (a, b))
    X, Z = [sim.unfold(v, n, 0, 4) for v in (x, z)]
    # Direct full polar problem on active row space.
    u, _, vh = np.linalg.svd(Z @ X.conj().T)
    d = sim.diagnostics(a, b, x, z, op)
    assert abs(np.linalg.norm(u @ vh @ X - Z) - d["best4"]) < 1e-9

    def delta(y):
        return sim.ref.entropy(y) - sim.ref.entropy(sim.reduced(y, n, range(4)))

    assert abs(delta(b) - delta(a) - d["loss4"]) < 1e-10
    assert d["best4"] < np.sqrt(-2 * np.expm1(-d["loss4"] / 2))


def test_replayed_gauge():
    run = sim.local.Adaptive(7)
    for op in sim.lift.strang(7, 4.0, 0.02):
        run.step(op)
    z = run.y.tensors
    key = sim.digest(z)
    replay = sim.local.Adaptive(7, y=z)
    assert np.linalg.norm(sim.matrix(z) - sim.matrix(replay.y.tensors)) < 1e-12
    replay.step(sim.mix(2, 2, sim.Q))
    assert key == sim.digest(z)
