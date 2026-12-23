"""Independent checks of the supplementary observer and exposure."""

import numpy as np
from . import campaign as sim, uncut


def test_uncut_coherent():
    n = 5
    y = sim.ref.root(sim.ref.rho(n, 1.4, 0.85))
    for op in sim.lift.strang(n, 1.4, 0.05):
        if op.kind == "mix":
            continue
        gate = sim.lift.DenseGate(sim.lift.doubled(op))
        trial = uncut.act(y, n, op.j, op.width, gate)
        assert np.linalg.norm(sim.exact_op(y, op) - trial) < 1e-12


def test_uncut_matches_spatial():
    n = 5
    run = sim.local.Adaptive(n)
    for op in sim.lift.strang(n, 64.0, 0.01):
        before = sim.matrix(run.y.tensors)
        left, w, g, _ = run.step(op)
        expected = uncut.act(before, n, left, w, g)
        observed = np.linalg.norm(sim.matrix(run.y.tensors) - expected)
        assert abs(observed - run.history[-1]["displacement"]) < 1e-11


def test_opposite_loss_corners():
    for n, v, t, high in [(5, 64.0, 0.2, False), (7, 1.4, 0.85, True)]:
        op = sim.mix(n // 2 - 1, 2, sim.Q)
        a = sim.ref.physical(n, v, t)
        x = sim.ref.root(a)
        F = sim.model.spin(n, sim.channel(n, op.j, op.width)).toarray()
        b = (1 - sim.Q) * a + sim.Q * (F @ a @ F.conj().T)
        row = sim.diagnostics(a, b, x, sim.ref.root(b), op)
        assert row["motion"] > 0.15
        assert row["loss4"] > 0.1 if high else row["loss4"] < 1e-4
        assert row["best4"] > 0.01 if high else row["best4"] < 0.001
