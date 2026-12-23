"""Physical transfer mappings, independently of trajectory accuracy."""

import numpy as np
import pytest
from .lift import local_ops, channels, convert
from .replay import CASES, tr
from .audit import audit
from ...cmi_loss_lift.s120 import reduced
from ...adaptive_spatial_siip.transfer import _contract


@pytest.mark.parametrize("i", range(6))
def test_hermitian_conversion(i):
    c = CASES[i]
    y, *_ = tr.initial(c.family, c.prep)
    engine = convert(y, {})
    assert np.linalg.norm(_contract(engine.y.tensors) - _contract(y)) < 1e-9


@pytest.mark.parametrize("i", [0, 2, 4])
def test_local_channels_agree(i):
    rng = np.random.default_rng(i)
    for term in channels.sequence(CASES[i], 0.07):
        _, local = channels.route(6, term)
        l, w, ops = local_ops(local, 6, 5)
        d = 2**w
        x = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        a = x @ x.conj().T
        a /= np.trace(a)
        got = sum(k @ a @ k.conj().T for k in ops)
        np.testing.assert_allclose(got, local.apply(a, l), atol=1e-12)
        np.testing.assert_allclose(sum(k.conj().T @ k for k in ops), np.eye(d), atol=1e-12)


def test_window_gain_matches_full_jordan_wigner():
    rng = np.random.default_rng(640)
    x = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
    x = x @ x.conj().T
    x /= np.trace(x)
    for term in channels.sequence(CASES[4], 0.04):
        l, w, ops = local_ops(term, 6, 5)
        interval = range(l, l + w)
        a = reduced(x, 6, interval)
        target = reduced(term.apply(x, 0), 6, interval)
        np.testing.assert_allclose(sum(k @ a @ k.conj().T for k in ops), target, atol=1e-12)


def test_regressions():
    audit()
