"""Locality, split-channel identity and connected pump accuracy controls."""

import numpy as np
import pytest

from . import pump_benchmark as bench
from . import pump_gaussian as gauss
from .pump import apply_channel
from .pump_channels import ChannelLift
from .pump_fock_test import fock_amplitude


@pytest.mark.parametrize("gamma", [0.0, 1.0])
@pytest.mark.parametrize("order", ["sites-first", "bonds-first"])
def test_full_channel_lift_agrees_with_split_density_and_positive_root(gamma, order):
    n = 4
    frame = gauss.vacuum(n)
    rho = np.zeros((2**n, 2**n))
    rho[0, 0] = 1.0
    lift = ChannelLift(n, gamma, n, 0, order)
    for h in (0.03, 0.125):
        for jump, fraction in lift.events:
            rho = apply_channel(rho, 0, jump, h * fraction)
        lift.advance(frame, h)
        x = fock_amplitude(frame)
        np.testing.assert_allclose(x @ x.T, rho, atol=3e-14, rtol=0)
        np.testing.assert_allclose(x, x.T, atol=3e-14, rtol=0)
        assert np.min(np.linalg.eigvalsh(x)) > -1e-13


def test_local_data_and_disjoint_layers(monkeypatch):
    sizes = []
    real_eigh = np.linalg.eigh

    def record(a):
        sizes.append(len(a))
        return real_eigh(a)

    monkeypatch.setattr(np.linalg, "eigh", record)
    gauss._stencil.cache_clear()
    for n in (32, 64):
        layers = list(gauss.layers(n, 1, 0, 0.125, 3, 1))
        assert len(layers) == 13
        for d, theta in layers:
            assert abs(d) <= 3 and len(theta) == n - abs(d)
        lift = ChannelLift(n, 1, 6, 1)
        assert max(len(q) for _, q in lift.cache.regions.values()) == 8
        lift.advance(gauss.vacuum(n), 0.125)
    assert max(sizes) == 9


@pytest.mark.parametrize("method,width,pad", [("channel", 8, 2), ("angle", 3, 2), ("prepare", 6, 0)])
def test_observer_never_feeds_gates(monkeypatch, method, width, pad):
    cfg = bench.Case(method, 16, 1.0, width, pad, horizon=0.03)
    summary, rows, final = bench.run(cfg)
    assert len(rows) == 5 and summary["solve_sites"] < 16
    monkeypatch.setattr(bench, "reference", lambda *args: pytest.fail("observer read"))
    unscored, _, replay = bench.run(cfg, observe=False)
    assert unscored["gates"] == summary["gates"]
    np.testing.assert_array_equal(final, replay)


def test_bounded_range_at_fixed_global_target():
    # Every observation must pass. At radius 4 the endpoint alone is misleading.
    def peak(gamma, radius):
        return bench.run(bench.Case("angle", 64, gamma, radius, 2))[0]

    narrow = peak(1.0, 4)
    assert narrow["terminal"] < 0.01 < narrow["peak"]
    wide = peak(1.0, 5)
    assert wide["endpoints"] == 38 and wide["solve_sites"] == 15
    assert 0.005 < wide["peak"] < 0.0055
    assert peak(0.0, 5)["peak"] > 0.5


def test_invalid_windows_and_times():
    for args in ((4, -1, 0, 1, 1, 0), (4, 0, 1, 0, 1, 0), (4, 1, 0, 1, 4, 0)):
        with pytest.raises(ValueError):
            gauss.bands(*args)
    with pytest.raises(ValueError):
        gauss.advance(gauss.vacuum(4), 1, 0, 1, 1, 0, 0)
    with pytest.raises(ValueError):
        ChannelLift(4, 1, 1, 0)
