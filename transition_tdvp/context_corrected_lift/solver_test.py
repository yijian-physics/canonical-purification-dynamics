"""Properties of the production boundary and held-out numerical transport."""

import ast, inspect
from pathlib import Path
import numpy as np
import pytest
from . import solver, predict, feedback
from .solver import Context, old, adj, norm, embed, rows
from .feedback import Revised
from ..cmi_loss_complexity import interior as m
from ..dynamical_markov.lift import strang


def unitary(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]


def canonical(raw):
    c = Revised(len(raw), y=raw)
    c.y.move_center(2)
    x = rows(old.block(c.y, 1, 4), 0, 4)
    u = x @ adj(x)
    _, _, g, _ = c.step(m.Op("mix", 2, 2, m.Q))
    pre = g.act(m.unfold(m.matrix(m.tt(raw)), 7, 1, 4)[None])[0]
    return u, m.matrix(c.y), old.defect(g), pre, c.history[-1]["displacement"]


@pytest.mark.parametrize("degenerate", [False, True])
def test_virtual_gauges(degenerate):
    rng = np.random.default_rng(2851)
    if degenerate:
        # GHZ paired columns have identical singular values.
        y = np.zeros((128, 128))
        y[0, 0] = y[-1, -1] = 1 / np.sqrt(2)
    else:
        y = m.ref.root(m.ref.bath_layer(m.ref.rho(7, 0.25, 0.2), 0.5))
    raw = m.matrix_to_mpo(y, 7).tensors
    M, a, d, pre, loss = canonical(raw)
    X = m.unfold(y, 7, 1, 4)
    assert norm(M - X @ adj(X)) < 1e-10 and d < 1e-8
    if degenerate:
        assert np.allclose(np.linalg.eigvalsh(M)[-2:], 0.5)
    altered = [t.copy() for t in raw]
    for i, z in enumerate(raw[:-1]):
        k = z.shape[-1]
        H = unitary(rng, k)
        if not degenerate:
            H *= np.linspace(0.5, 2, k)
        altered[i] = altered[i] @ H
        altered[i + 1] = np.einsum("ij,jab->iab", np.linalg.inv(H), altered[i + 1])
    Q, b, d, post, lost = canonical(altered)
    # Degenerate retained subspaces can give different representatives after a cut.
    print(degenerate, norm(Q - M), norm(pre - post), norm(a - b), loss, lost)
    assert norm(Q - M) < 1e-10 and norm(pre - post) < 2e-7 and d < 1e-8
    assert norm(a - b) <= norm(pre - post) + loss + lost + 1e-10


def test_kraus_freedom_nonunital_and_tomography():
    rng = np.random.default_rng(129)
    a = unitary(rng, 2)
    K = [a @ np.diag([1, 0.8]), a @ np.array([[0.0, 0.6], [0.0, 0.0]])]
    L = [sum(x * y for x, y in zip(v, K)) for v in unitary(rng, 2)]

    def channel(r, j):
        return sum(g @ r @ adj(g) for g in K)

    xs = []
    for mode in (0, 1, 2):
        c = Revised(5)
        c.coherent(2, 1, a)
        if mode == 0:
            c.update(2, 1, channel)
        else:
            c.channel(2, 1, K if mode == 1 else L)
        xs.append(m.matrix(c.y))
    assert max(norm(x - xs[0]) for x in xs) < 1e-10
    x = np.outer(a[:, 0], a[:, 0].conj())
    desired = np.kron(
        np.diag([1.0, 0.0, 0.0, 0.0]),
        np.kron(m.ref.root(channel(x, 2)), np.diag([1.0, 0.0, 0.0, 0.0])),
    )
    assert norm(xs[0] - desired) < 1.0e-8
    with pytest.raises(ValueError):
        c.channel(2, 1, [0.25 * a])


def test_locality_and_degenerate_span_failure():
    y = m.ref.root(m.ref.bath_layer(m.ref.rho(7, 0, 0.2), 0.5))
    raw = m.matrix_to_mpo(y, 7).tensors
    a = Revised(7, raw)
    b = Context(7, raw)
    op = m.Op("mix", 2, 2, m.Q)
    a.step(op)
    b.step(op)
    assert all(np.array_equal(x, z) for x, z in zip(a.y.tensors, b.y.tensors))
    assert a.history[-1]["feedback"]["reason"] == "cold"
    assert a.bill()["max_fit"] == 6 and a.bill()["max_width"] == 4
    expected = m.ref.root((1 - m.Q) * (y @ y) + m.Q * m.flip(y @ y, 2, 2))
    assert norm(m.matrix(a.y) - expected) < 1e-7
    gate = old.fit(
        m.reduced(y @ y, 7, range(6)), m.reduced(expected @ expected, 7, range(6)), 1, 4
    )[0]
    # A joint training span can be much smaller than the doubled window.
    assert gate.basis.shape[1] < 4**4


def test_memory_copy_reset_and_support():
    a = Revised(7)
    for op in strang(7, 1.0, 0.01):
        a.step(op)
    b = a.duplicate()
    assert not np.shares_memory(a.mem[0][2], b.mem[0][2])
    original = len(a.history)
    b.step(m.Op("mix", 2, 2, 0.01))
    assert len(a.history) == original and b.history[-1]["feedback"]["reason"] == "intervening gate"
    for _ in range(7):
        b.step(m.Op("mix", 2, 2, 0.01))
    logs = [r["feedback"] for r in b.history[original:]]
    assert [r["age"] for r in logs] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert len(b.mem) == 1 and b.mem[0][2].shape == (16, 16)
    assert all(r["hi"] - r["lo"] == 6 and r.get("request", 0) < 0.002001 for r in logs)


def test_source_boundary():
    for module in [solver, predict, feedback]:
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module in (
                    "solver",
                    "time",
                    "copy",
                    "adaptive_local_lift",
                    "dynamical_markov.lift",
                    "predict",
                    "local_lift_comparison.core",
                )
            elif isinstance(node, ast.Import):
                assert all(a.name == "numpy" for a in node.names)
            elif isinstance(node, ast.Attribute):
                assert node.attr not in {
                    "rho",
                    "root",
                    "dense",
                    "to_matrix",
                    "expose",
                    "evolve",
                    "loss",
                    "optimum",
                    "load",
                    "read_text",
                }
    assert set(inspect.signature(Context.channel).parameters) == {"self", "j", "d", "K"}
    assert [
        s for s in vars(Revised) if not s.startswith("_") and callable(getattr(Revised, s))
    ] == ["correct"]


def test_unseen_exterior_unitary():
    rng = np.random.default_rng(781)
    a = Revised(8)
    for i in range(7):
        a.coherent(i, 2, unitary(rng, 4))
    b = a.duplicate()
    h = unitary(rng, 4)
    b.coherent(6, 2, h)
    op = m.Op("mix", 2, 2, 0.05)
    a.step(op)
    b.step(op)
    a.coherent(6, 2, h)
    assert norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-6


def test_unsuccessful_correction_preserves_base_gate(monkeypatch):
    # Exercise the rejection path even when the published gates all pass its check.
    from copy import deepcopy
    from ..dynamical_markov.lift import DenseGate

    raw = m.matrix_to_mpo(m.ref.root(m.ref.rho(5, 1.0, 0.3)), 5).tensors
    a = Revised(5, raw)
    a.step(m.Op("mix", 1, 2, 0.04))
    before = deepcopy(a.history)
    b = a.duplicate()
    b.mode = "fit"
    op = m.Op("mix", 2, 2, 0.05)
    b.step(op)
    monkeypatch.setattr(feedback, "compact", lambda X, T: DenseGate(-np.eye(len(X))))
    a.step(op)
    assert a.history[:-1] == before
    assert a.history[-1]["feedback"]["reason"] == "rollback"
    assert norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-12


def test_signed_root_disagreement_visible_even_at_zero_overlap():
    from .polar import experiments

    states = list(experiments())[:5]
    _, _, positive, X, Z, *_ = states[0]
    _, _, negative, Y, T, *_ = states[4]
    assert norm(X @ adj(X) - Y @ adj(Y)) < 1e-12
    assert norm(Z - T) == 0
    assert abs(norm(Y - X) - 0.08) < 1.0e-12
    assert norm(m.matrix(m.tt(positive)) - m.matrix(m.tt(negative))) > 0.07
