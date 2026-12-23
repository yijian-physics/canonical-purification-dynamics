"""Unit and integration checks for same-input retry and endpoint accounting."""

from dataclasses import replace

import numpy as np
import pytest

from ...compact_siip import scaling, rank_retry
from . import layer


def fake_chain(rank):
    return [np.zeros((1, 4, rank)), np.zeros((rank, 4, 1))]


def test_rule_applies_to_each_cut():
    assert rank_retry.expensive_growth(fake_chain(4), fake_chain(5))
    assert not rank_retry.expensive_growth(fake_chain(8), fake_chain(9))
    with pytest.raises(ValueError):
        rank_retry.expensive_growth([], fake_chain(1))


@pytest.mark.parametrize("timeout", [False, True])
def test_once_and_keep_genuine_growth(timeout):
    calls = []
    original = fake_chain(2)
    p = scaling.Policy()

    def kernel(y, op, end, *, policy, seconds):
        assert y is original and 0 <= seconds <= 1
        calls.append((policy, seconds))
        r = scaling.Runner(policy, seconds)
        r.accept(0.0, y)
        r.info.update(
            inexact_steps=int(bool(policy.inexact)),
            misses=1,
            corrected=1,
            solves=1,
            details=[dict(active=1, full=1, method="test")],
            iterations=2,
            matvecs=3,
        )
        if timeout and not policy.inexact:
            r.info["status"] = "budget"
        else:
            r.accept(end, fake_chain(3))
        return r.finish()

    path, stats = rank_retry.expose_once(kernel, original, {}, 1.0, policy=p, seconds=1.0)
    assert len(calls) == 2 and calls[1][1] <= calls[0][1]
    assert calls[0][0] == p and calls[1][0] == replace(p, inexact=0.0)
    assert stats["strict_retries"] == 1 and stats["iterations"] == 4 and stats["matvecs"] == 6
    assert len(stats["details"]) == 2 and stats["retry_trial_rank"] == 3
    assert stats["steps"] == len(path) - 1
    if timeout:
        assert len(path) == 1 and stats["status"] == "budget"
    else:
        assert len(path) == 2 and stats["max_rank"] == 3
        assert stats["retry_survived"] and stats["retry_distance"] == 0.0


def test_opening_trial_and_strict_root():
    c = layer.protocol
    n = 17
    p = scaling.Policy()
    h, l = c.terms(n, 0.5)
    states, _ = scaling.evolve(None, [0.0, 0.001], c.generator(n, h, l), strings=(h, l), policy=p)
    y = states[-1][1]
    args = (y, {0: c.X, 2: c.X}, c.exposure(0.001, 9.0)[0])
    trial, loose = scaling.expose(*args, policy=p)
    fixed, strict = scaling.expose(*args, policy=replace(p, inexact=0.0))
    accepted, s = rank_retry.expose_once(scaling.expose, *args, policy=p)
    assert layer.ref.digest(fixed) == layer.ref.digest(accepted)
    assert s["max_rank"] == strict["max_rank"] < loose["max_rank"]
    assert s["iterations"] == strict["iterations"] + loose["iterations"]
    assert s["retry_trial_rank"] == loose["max_rank"]
    assert s["retry_distance"] > 0 and not s["retry_survived"]
    assert s["steps_log"][-1]["iterations"] == s["iterations"]
    assert s["matvecs"] == sum(f["matvecs"] for f in s["details"])
    assert trial[-1][0] == accepted[-1][0] and accepted[-1][0] == args[-1]


@pytest.mark.parametrize("n", [5, 7])
def test_observer_static_integrands(n):
    """Check the phase-subtracted bounds on all computational words."""
    from scipy.linalg import expm
    from ...dynamical_markov.model import spin, terms
    from .phase import constants

    h, jumps = terms(n, 0.5)
    x = sum(c * spin(n, p).toarray() for c, p in h[: len(jumps)])
    d = sum(c * spin(n, p).toarray() for c, p in h[len(jumps) :])
    dx = d @ x - x @ d
    xx = x @ (-dx) + dx @ x
    dd = d @ dx - dx @ d
    alpha = np.diag(xx)
    for t in (0.001, 0.01, 0.2):
        cd, cx = constants(n, t)
        g = expm(-1j * t * x)
        for fraction in (0.0, 0.25, 0.5):
            q = np.exp(-1j * t * fraction * np.diag(d))[:, None] * g
            assert np.linalg.norm(dd @ q, axis=0).max() <= cd
        assert np.linalg.norm(xx @ g - g * alpha, axis=0).max() <= cx
