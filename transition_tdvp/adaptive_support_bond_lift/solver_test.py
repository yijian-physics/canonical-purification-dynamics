"""Check production isolation, numerical invariants, retry semantics and all split paths."""

import ast, inspect
from copy import deepcopy
import numpy as np
import pytest
from . import solver as s
from .solver import Adaptive, Revised, adj, old, norm, rows
from .pilot import m


def unitary(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]


def op(j, q=0.11):
    return m.Op("mix", j, 2, q)


@pytest.mark.parametrize("j,d", [(0, 1), (4, 1), (0, 2), (3, 2)])
def test_complex_nonunital_kraus(j, d):
    rng = np.random.default_rng(771 + j + d)
    k = 2**d
    raw = unitary(rng, 3 * k)[:, :k].reshape(3, k, k)

    def channel(x, off):
        assert j == off
        return sum(g @ x @ adj(g) for g in raw)

    results = []
    for Ks in [raw, np.einsum("ij,jab->iab", unitary(rng, 3), raw), None]:
        a = Adaptive(5)
        if Ks is None:
            a.update(j, d, channel)
        else:
            a.channel(j, d, Ks)
        assert a.history[-1]["r"] == 4
        results.append(m.matrix(a.y))
    ref = m.ref.root(channel(np.diag([1] + [0] * (k - 1)), j))
    target = np.kron(
        np.diag([1] + [0] * (2**j - 1)), np.kron(ref, np.diag([1] + [0] * (2 ** (5 - j - d) - 1)))
    )
    assert max(norm(y - target) for y in results) < 2e-7
    with pytest.raises(ValueError):
        a.channel(j, d, raw * 0.9)
    with pytest.raises(ValueError):
        a.update(j, d, lambda x, _: x.T)
    assert len(a.history) == 1


@pytest.mark.parametrize("degenerate", [False, True])
def test_gauge(degenerate):
    if degenerate:
        x = np.zeros((128, 128), complex)
        x[0, 0] = x[-1, -1] = 2**-0.5
    else:
        x = m.ref.root(m.ref.bath_layer(m.ref.rho(7, 0.7, 0.23), 0.21))
    orig = m.matrix_to_mpo(x, 7).tensors
    alt = deepcopy(orig)
    rng = np.random.default_rng(422)
    for i, c in enumerate(orig[:-1]):
        k = c.shape[-1]
        U = unitary(rng, k) * np.linspace(0.6, 2, k)
        alt[i] = alt[i] @ U
        alt[i + 1] = np.einsum("ij,jab->iab", np.linalg.inv(U), alt[i + 1])

    def run(y):
        a = Adaptive(7, y=y)
        l, w, g, _ = a.step(op(2))
        assert old.defect(g) < 1e-8
        return (
            (l, w),
            g.act(m.unfold(x, 7, l, w)[None])[0],
            m.matrix(a.y),
            a.history[-1]["displacement"],
        )

    (l, A, X, u), (k, B, Y, v) = run(orig), run(alt)
    assert l == k and norm(A - B) < 3e-7 and norm(X - Y) <= norm(A - B) + u + v + 1e-10


def unchanged(a, b):
    assert a.y.center == b.y.center and all(
        np.array_equal(x, z) for x, z in zip(a.y.tensors, b.y.tensors)
    )
    assert a.clock == b.clock and a.history == b.history and np.array_equal(a.height, b.height)
    assert len(a.mem) == len(b.mem)
    for x, y in zip(a.mem, b.mem):
        assert all(np.array_equal(v, w) for v, w in zip(x, y))


@pytest.mark.parametrize("mix", [True, False])
def test_atomic_on_exception_and_guard(mix, monkeypatch):
    a = Adaptive(7)
    a.step(op(1))
    b = a.duplicate()

    def call():
        if mix:
            a.step(op(4))
        else:
            a.coherent(5, 2, np.eye(4))

    a.workspace_bytes = 1
    with pytest.raises(MemoryError):
        call()
    unchanged(a, b)
    assert a.failed[-1]["reason"] == "MemoryError" and not hasattr(a, "_map")
    a.workspace_bytes = s.WORKSPACE

    def fail(*args):
        raise ArithmeticError()

    monkeypatch.setattr(s, "split", fail)
    with pytest.raises(ArithmeticError):
        call()
    unchanged(a, b)
    assert len(a.failed) == 2 and len(b.failed) == 0


def test_nonunitary():
    a = Adaptive(7)
    b = a.duplicate()
    with pytest.raises(ArithmeticError):
        a.coherent(2, 1, 0.9 * np.eye(2))
    unchanged(a, b)


def test_workspace_fallback(monkeypatch):
    a = Adaptive(9)
    b = a.duplicate()
    b.arm = "44"
    monkeypatch.setattr(a, "more", lambda q: (4, 6))
    a.workspace_bytes = s.workspace(a.y, 1, 4, 1, 4)[0]
    a.step(op(2))
    b.step(op(2))
    r = a.history[0]
    assert r["r"] == 4 and r["trials"][1]["reason"] == "workspace" and r["trials"][0]["selected"]
    assert len(r["queries"]) == 1 and norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-12


def test_rejected_uses_common_frame(monkeypatch):
    from ..dynamical_markov.lift import DenseGate

    a = Adaptive(7)
    b = a.duplicate()
    b.arm = "44"
    orig = s.propose

    def sabotage(*args):
        x, g, T, q = orig(*args)
        if args[-1] > 4:
            g = DenseGate(-np.eye(256))
            g.residual = norm(g.act(x) - T)
        return x, g, T, q

    monkeypatch.setattr(s, "propose", sabotage)
    monkeypatch.setattr(a, "more", lambda q: (4, 6))
    a.step(op(3))
    b.step(op(3))
    r = a.history[0]
    assert r["r"] == 6 and r["chosen_r"] == 4 and r["trials"][1]["own_on_target"] > 1.9
    assert a.clock["rejected_s"] > 0 and norm(m.matrix(a.y) - m.matrix(b.y)) < 1e-12
    assert len(a.history) == a.bill()["gates"] == len(a.mem) == 1


def test_feedback_reset_and_reach():
    a = Adaptive(9)
    for j in (1, 2, 3, 4, 4):
        a.step(op(j, 0.005))
    assert [h["feedback"]["age"] for h in a.history] == [0, 1, 2, 3, 0]
    a.coherent(1, 1, np.eye(2))
    a.step(op(4))
    assert a.history[-1]["feedback"]["reason"] == "intervening gate"
    assert a.clock["gates"] == len(a.history)
    for row in a.history:
        if "queries" in row:
            assert all(
                0
                <= row["off"]
                <= p["off"]
                <= p["left"]
                <= row["j"]
                < row["j"] + 2
                <= p["left"] + p["w"]
                <= p["off"] + p["r"]
                <= row["off"] + row["r"]
                <= 9
                for p in row["queries"]
            )


@pytest.mark.parametrize("k,cap", [(1, 32), (33, 48), (50, 64), (70, 80), (81, 128), (130, 128)])
def test_spectral_tiers(k, cap):
    a = np.zeros((132, 132))
    a[np.arange(k), np.arange(k)] = k**-0.5
    z = a.reshape(33, 16, 33)
    cores, cuts, size = s.split(z, 2, 128, 2e-5, 0.0005)
    c = cuts[0]
    assert c["rank"] == min(128, k) and c["cap"] == cap
    assert abs(size**2 + c["discard"] ** 2 - 1) < 1e-10
    R = cores[0].reshape(132, -1) @ cores[1].reshape(-1, 132)
    assert abs(norm(a - R) - np.hypot(c["discard"], 1 - size)) < 1e-10


def test_coherent_grow_and_shrink():
    rng = np.random.default_rng(812)
    # Six-site product of Bell pairs across the centre, one vacuum at the right.
    psi = np.kron(np.eye(8).ravel() / np.sqrt(8), [1.0, 0.0])
    y = np.outer(psi, psi)
    a = Adaptive(7, y=m.matrix_to_mpo(y, 7))
    a.coherent(2, 2, np.eye(4))
    assert a.history[-1]["cuts"][0]["rank"] == 64 and a.y.max_bond == 128
    swap = np.eye(4)[[0, 2, 1, 3]]
    for j in [2, 1]:
        a.coherent(j, 2, swap)
    disentangle = np.eye(4)
    disentangle[np.ix_([0, 3], [0, 3])] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    a.coherent(0, 2, disentangle)
    assert a.history[-1]["cuts"][0]["rank"] == 1
    assert a.bill()["rank_raises"] > 0


def test_svd_recovery(monkeypatch):
    z = np.eye(4).reshape(1, 16, 1) / 2

    def broken(*a, **kw):
        raise np.linalg.LinAlgError()

    monkeypatch.setattr(np.linalg, "svd", broken)
    assert s.split(z, 2, 32, 2e-5, 0)[1][0]["retry"]
    monkeypatch.setattr(s.base, "compact", broken)
    a = Adaptive(5)
    a.step(op(1))
    assert a.history[-1]["trials"][0]["svd_retry"]


def test_static_boundary():
    assert list(inspect.signature(Adaptive.channel).parameters) == ["self", "j", "d", "K"]
    for node in ast.walk(ast.parse(inspect.getsource(s))):
        if isinstance(node, ast.ImportFrom):
            assert node.module in {
                "dataclasses",
                "time",
                "copy",
                "scipy.linalg",
                "context_corrected_lift",
                "context_corrected_lift.feedback",
                "context_corrected_lift.predict",
            }
        if isinstance(node, ast.Import):
            assert all(a.name == "numpy" for a in node.names)
        if isinstance(node, ast.Attribute):
            assert node.attr not in {
                "root",
                "rho",
                "to_matrix",
                "optimum",
                "loss",
                "evolve",
                "expose",
                "load",
                "read",
                "read_text",
                "dense",
                "seed",
                "random",
            }
