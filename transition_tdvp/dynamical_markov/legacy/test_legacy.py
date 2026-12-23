"""Fast negative checks for the independent endpoint audit."""

import pytest
from .audit import check_path, checkpoints, expected, read


def test_inventory_and_physical_opening():
    assert {suite: len(cases) for suite, cases in expected().items()} == {
        "short": 27,
        "long": 7,
        "spatial": 5,
        "historical": 2,
    }
    assert checkpoints("short", ("S120", 10, "quench", 0.0, 1.0))[:2] == [0.01, 0.02]
    assert checkpoints("short", ("pump", 64, "vacuum", 0.0, 0.5))[0] == 0.001


def test_missing_nonpeak_endpoint_and_strict_threshold():
    case = ("SWSSB", 16, "iid", 0.0, 1.0)
    run = dict(
        steps=4, forces=16, missed=0, seconds=0.1, setup=0.01, peak=0.009, final=0.009, peak_t=1.0
    )
    data = [dict(t=i / 4, error=0.009 if i == 4 else 0.0) for i in range(5)]
    check_path("short", case, run, data)
    with pytest.raises(AssertionError):
        check_path("short", case, dict(run, steps=3), data[:2] + data[3:])
    data[-1]["error"] = 0.01
    with pytest.raises(AssertionError):
        check_path("short", case, dict(run, peak=0.01, final=0.01), data)


def test_nonfinite_timing_is_invalid(tmp_path):
    path = tmp_path / "row.csv"
    path.write_text("seconds,peak\nNaN,0.001\n")
    with pytest.raises(AssertionError):
        read(path)


def test_event_extension_and_signed_gaussian_export():
    import numpy as np
    from .transfer import events, export_angle
    from ...swssb_unconditioned.reference import _mean_event
    from ...coherent import make_fermion
    from ...loss_siip.gaussian_study import supplied

    n = 6
    rng = np.random.default_rng(321)
    v = rng.standard_normal(2**n) + 1j * rng.standard_normal(2**n)
    rho = np.outer(v, v.conj()) / np.vdot(v, v)
    y = events(n, 0.8)(rho)
    np.testing.assert_allclose(
        y.diagonal(), n * (_mean_event(n, 0.8) @ rho.diagonal() - rho.diagonal()), atol=1.0e-12
    )
    np.testing.assert_allclose(y, y.conj().T, atol=1.0e-12)
    assert abs(np.trace(y)) < 1.0e-12
    angle = supplied(n, "thermal", 1.0).initial()
    y = export_angle(angle)
    np.testing.assert_allclose(y, make_fermion(n).reference_root(1.0), atol=5.0e-8)
    e, u = np.linalg.eigh(angle)
    e[0] += np.pi
    np.testing.assert_allclose(export_angle((u * e) @ u.T), -y, atol=1.0e-12)
