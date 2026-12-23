"""Independent checks of complex paired gates, CMI loss and the two clocks."""

import numpy as np
from scipy.linalg import expm

from factor_tdvp.tangent_solver import tn, matrix
from ..local_lift_comparison import core
from ..cmi_loss_lift.s120 import reduced, entropy
from .lift import Lift, doubled, Op, reconstruct, strang
from .lift_observe import Prefix, exact_op
from . import reference as ref


def test_complex_doubled_gates():
    rnd = np.random.default_rng(149)
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    for name, p in [
        ("z", z),
        ("zz", np.kron(z, np.kron(np.eye(2), z))),
        ("xx", np.kron(x, x)),
        ("w", np.kron(x, np.kron(np.eye(2), x))),
    ]:
        d = len(p)
        n = d.bit_length() - 1
        op = Op(name, 0, n, 0.37)
        u = p if name == "w" else expm(-1j * op.arg * p)
        y = rnd.normal(size=(d, d)) + 1j * rnd.normal(size=(d, d))
        expected = u @ y @ u.conj().T
        g = doubled(op)
        actual = tn.to_matrix(g @ tn.to_interleaved(y, n), n)
        assert np.linalg.norm(actual - expected) < 1.0e-13
        assert np.linalg.norm(exact_op(y, op) - expected) < 1.0e-13
        assert np.linalg.norm(g @ g.conj().T - np.eye(d * d)) < 1.0e-13


def test_local_polar_loss():
    n = 5
    # One physical channel. Compare the four entropy expression with the increment.
    a = ref.rho(n, 0.5, 0.4)
    y = ref.root(a)
    run = Lift(n, 3, 4, 16)
    run.y = tn.from_dense(tn.to_interleaved(y, n), n)
    assert np.linalg.norm(core.physical_marginal(run.y, 0, 4) - reduced(a, n, range(4))) < 1.0e-12
    s = Op("mix", 1, 2, 0.23)
    left, w, g, _ = run.step(s)
    obs = Prefix(a)
    metrics = obs.advance(s, left, w, g)
    buf = sorted(set(range(left, left + w)) - {1, 2})

    def cmi(q):
        return (
            entropy(reduced(q, n, range(left, left + w)))
            + entropy(reduced(q, n, [0, 3, 4]))
            - entropy(reduced(q, n, buf))
            - entropy(q)
        )

    assert abs(cmi(a) - cmi(obs.r) - metrics["loss"]) < 1.0e-12
    dense_gate = g.act(np.eye(4**w)[None])[0]
    assert np.linalg.norm(dense_gate @ dense_gate.conj().T - np.eye(4**w)) < 1.0e-11
    assert abs(np.linalg.norm(matrix(run.y) - obs.y) - metrics["local"]) < 1.0e-7


def test_fixed_time_and_polar_global_control():
    n = 5
    run = Lift(n, n, n, 16)
    obs = Prefix(ref.rho(n, 0.5, 0.0))
    for op in strang(n, 0.5, 0.04):
        l, w, g, c = run.step(op)
        obs.advance(op, l, w, g)
        assert np.linalg.norm(matrix(run.y) - obs.y) < 1.0e-6
    original = matrix(run.y)
    for t in (0.2, np.log(2), 1.2):
        trial = run.duplicate()
        for op in reconstruct(n, t):
            trial.step(op)
        target = ref.root(ref.bath_layer(obs.r, -np.expm1(-t)))
        assert np.linalg.norm(matrix(trial.y) - target) < 1.0e-6
        assert np.array_equal(matrix(run.y), original)


def test_split_order():
    errors = []
    for count in [4, 8]:
        a = ref.rho(5, 0.5, 0.0)
        for i in range(count):
            for op in strang(5, 0.5, 0.3 / count):
                a = exact_op(a, op)
        errors.append(np.linalg.norm(a - ref.rho(5, 0.5, 0.3)))
    assert 3.9 < errors[0] / errors[1] < 4.1
