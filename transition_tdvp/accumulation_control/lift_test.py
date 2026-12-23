"""Small physical probes for the opt-in adaptive unitary fit."""

from copy import deepcopy

import numpy as np
import pytest

from ..interacting_scaling.regression.lift import convert
from ..multilayer_scaling.config import HERE
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.worker import digest, kraus, load
from . import lift


def _input():
    return load(HERE / "inputs/11c.npz")


def test_zero_near_zero_and_stale():
    a = lift.make(_input(), 25, feedback=True)
    old = digest(a.y.tensors)
    *_, lost = a.channel(2, 3, kraus(0.0))
    assert lost == 0 and old == digest(a.y.tensors)
    old = matrix(a.y.tensors)
    a.channel(2, 3, kraus(1.0e-14))
    z = matrix(a.y.tensors)
    assert np.linalg.norm(old - z) < 4.0e-5
    assert np.linalg.norm(z - z.conj().T) < 1.0e-11
    assert abs(np.linalg.norm(z) - 1) < 1.0e-11
    assert (2, 3) in a.messages
    a.coherent(0, 1, np.diag(np.exp([1j * 0.31, -1j * 0.31])))
    assert not a.messages


def test_restricted_map():
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    K = kraus(0.13)
    W = np.kron(np.eye(4), x)
    z = np.arange(64.0).reshape(8, 8)
    z = z + z.T
    r = lift.restricted(K, 2, 3, 0, 3)
    assert np.linalg.norm(lift.apply(r, z) - 0.87 * z - 0.13 * W @ z @ W) < 1.0e-10
    # Crossing a cut with a genuinely entangling unitary invalidates this record.
    controlled = np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    assert lift.restricted([controlled], 2, 2, 0, 3) is None
    assert lift.transport({(0, 3): (1, z)}, 2, 2, [controlled], 2) == {}
    assert lift.transport({(0, 3): (2, z)}, 4, 3, K, 2) == {}


def test_transactional_trial_and_rejected_update(monkeypatch):
    a = lift.make(_input(), 25, feedback=True)
    a.channel(2, 3, kraus(0.002))
    before = digest(a.y.tensors)
    prior = deepcopy(a.messages)
    history = deepcopy(a.history)
    pref = a.a.center
    count = [0]
    saved = lift.trial

    def inject(*args):
        obj = saved(*args)
        count[0] += 1
        if count[0] == 2:
            raise ArithmeticError("fault after alternative split")
        return obj

    with monkeypatch.context() as p:
        p.setattr(lift, "trial", inject)
        with pytest.raises(ArithmeticError):
            a.channel(4, 3, kraus(0.002))
    assert a.history == history and a.a.center == pref and digest(a.y.tensors) == before
    assert set(a.messages) == set(prior)
    for k in prior:
        np.testing.assert_array_equal(prior[k][1], a.messages[k][1])
    clone = deepcopy(a)
    clone.balanced = False
    with monkeypatch.context() as p:
        p.setattr(lift, "better", lambda *_: False)
        a.channel(4, 3, kraus(0.002))
        clone.channel(4, 3, kraus(0.002))
    assert digest(a.y.tensors) == digest(clone.y.tensors)
    for k in clone.messages:
        np.testing.assert_array_equal(a.messages[k][1], clone.messages[k][1])


def test_gauge_and_gate():
    z = _input()
    reference = convert(z, {"small": 4.0e-5, "m": 20, "cut": 3.0e-5, "eps": 3.0e-5})
    a = lift.make(z, 25)
    q = np.linalg.qr(np.random.default_rng(7).normal(size=(len(z[3]), len(z[3]))))[0]
    z[2] = z[2] @ q
    z[3] = (q.T @ z[3].reshape(len(q), -1)).reshape(z[3].shape)
    b = lift.make(z, 25)
    l, w, U, lost = a.channel(2, 3, kraus(0.002))
    b.channel(2, 3, kraus(0.002))
    assert w <= 6 and w < 11 and a.history[-1]["defect"] < 1.0e-10
    assert all(t.shape[-1] <= 32 for t in a.a.tensors[l : l + w - 1])
    assert np.linalg.norm(matrix(a.y.tensors) - matrix(b.y.tensors)) < 1.0e-7
    x = lift.chart(lift.old.block(reference.a, l, w), w)
    y = lift.chart(lift.old.block(a.a, l, w), w)
    assert abs(np.linalg.norm(U.act(x) - y) - a.history[-1]["displacement"]) < 1.0e-10
    assert abs(lost - a.history[-1]["discard"]) < 1.0e-20
    v = np.random.default_rng(8).normal(size=(1, 4**w, 2, 2))
    v = v[..., 0] + 1j * v[..., 1]
    assert abs(np.linalg.norm(U.act(v)) - np.linalg.norm(v)) < 1.0e-10
    assert not a.messages


def test_transport_and_clipping():
    a = lift.make(_input(), 25, feedback=True, balanced=False, grow=False)
    for j in (2, 4, 6, 8, 0, 2):
        a.channel(j, 3, kraus(0.002))
    t = a.history[-1]
    assert t["feedback"]["age"] == 5
    assert t["feedback"]["shift"] <= 0.00080000001
    assert t["moment_bytes"] == 5 * 8 * 8 * 16
    assert t["post_marginal"] <= t["trials"][0]["post_marginal"]
    assert t["width"] == 5
