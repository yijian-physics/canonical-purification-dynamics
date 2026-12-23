"""Orientation, determinant objective, cache locality and independent references."""
import csv

import numpy as np
import pytest
from scipy.linalg import expm

from transition_tdvp.cmi_loss_lift import gaussian as g
from transition_tdvp.offcritical_siip.pump import reference


@pytest.mark.parametrize("t", [0., .125, 1., 4.])
def test_open_chain_reference(t):
    n = 16
    z = reference(n, t, 0.).slater_orbitals()
    ref = np.vstack([z[::2], z[1::2]])
    q = g.thermal(n, t)
    x = g.frame(q)
    assert g.signed_error(x, ref) < 8e-8
    x[:, 0] *= -1
    assert g.signed_error(x, ref) == pytest.approx(2.)
    v = np.eye(n)[3]+np.eye(n)[4]
    d = expm(-.125*np.outer(v, v)/2)
    np.testing.assert_allclose(g.forward(q, 3, .125), d@q@d, atol=1e-14)


def test_regularized_determinant_maximum():
    n, s, w, ridge = 14, 5, 4, 1e-5
    q = g.thermal(n, 1.)
    r = g.forward(q, s+1, .125)
    gate = g.fit(q, r, s, w, ridge)
    x, y = g.frame(q), g.frame(r)
    i = g.rows(n, s, w)
    gram = y.T @ x
    m = x[i] @ np.linalg.solve(gram, y[i].T)
    eye = np.eye(len(gate))
    rotated = x.copy()
    g.rotate(rotated, s, gate)
    assert np.linalg.det(y.T@rotated) == pytest.approx(
        np.linalg.det(gram)*np.linalg.det(eye-m+gate@m), abs=2e-12)
    reg = (m+ridge*eye)/(1+2*ridge)
    a = reg @ np.linalg.inv(eye-reg)
    val = np.linalg.det(eye-reg+gate@reg)
    upper = np.linalg.det(eye-reg)*np.prod(1+np.linalg.svd(a, compute_uv=False))
    assert val == pytest.approx(upper, abs=1e-9)
    assert val > 0
    with pytest.raises(ValueError):
        g.fit(q, r, s, w, 0.)


def test_cache_and_observers():
    small, large = g.Local(48, 1., 6, 3, 5), g.Local(80, 1., 6, 3, 5)
    for circuit in small, large:
        assert max(len(r) for _, r in circuit.cache.regions.values()) <= 22
    for j in range(12):
        us = small.gate(small.events[j][0], .125)
        ul = large.gate(large.events[j][0], .125)
        assert us[0] == ul[0]
        np.testing.assert_allclose(us[1], ul[1], atol=1e-12)
    a, _, gates = g.trajectory(20, 1., 6, 2, 3, duration=.125, observe=True)
    assert len(gates) == 37
    assert a['peak_orthogonality'] < 1e-10
    assert a['peak_fit_split'] <= sum(row['fit'] for row in gates)+1e-9
    single = g.isolated(20, 1., 0, 6, h=.0625, collar=2, pad=3)
    for key in ("cmi", "loss", "local", "fit", "baseline"):
        assert gates[0][key] == pytest.approx(single[key], abs=3e-11)


def test_stored_sweep_consistency():
    def records(name):
        with (g.OUT / ("gaussian_"+name+".csv")).open() as f:
            return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    rows = records("endpoints")
    gates = records("gates")
    for row in rows+gates+records("isolated"):
        assert np.isfinite(list(row.values())).all()
    for summary in records("runs"):
        e = [r for r in rows if r['case'] == summary['case']]
        assert len(e)*summary['dt'] == summary['duration']
        assert summary["peak_orthogonality"] < 1e-9
        for key in e[0].keys()-{'case', 'end'}:
            assert max(r[key] for r in e) == summary['peak_'+key]
        records_here = [r for r in gates if r['case'] == summary['case']]
        if records_here:
            assert len(records_here) == summary['count']
            assert all(-2e-11 <= r['loss'] <= r['cmi']+2e-11 for r in records_here)
            assert summary['peak_fit_split'] <= sum(r['fit'] for r in records_here)+1e-9
