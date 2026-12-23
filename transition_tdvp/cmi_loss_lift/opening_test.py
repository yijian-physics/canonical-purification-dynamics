"""Tests of the polarized small-time regime."""
import csv
import numpy as np
import pytest

from transition_tdvp.cmi_loss_lift import opening as o


def test_leading_coefficients_against_spins():
    t = 1e-6
    coeff = o.tangent(8, 1)
    actual = o.exact(8, t, 4)
    for key in ("cmi", "loss"):
        assert actual[key]/t == pytest.approx(coeff[key], rel=2e-4)
    for key in ("motion", "defect"):
        assert actual[key]/np.sqrt(t) == pytest.approx(coeff[key], rel=.008)


def test_plane_and_fold():
    rng = np.random.default_rng(267)
    x = rng.normal(size=(64, 64))
    delta = rng.normal(size=(3, 3))
    np.testing.assert_array_equal(o.fold(o.unfold(x, 6, 1, 3), 6, 1, 3), x)
    y = o.rotate(x, 6, 1, delta)
    np.testing.assert_allclose(o.rotate(y, 6, 1, -delta), x, atol=2e-14)


def test_recorded_prefixes():
    def records(name):
        with (o.OUT / ("opening_"+name+".csv")).open() as f:
            return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    gates, sweeps, bonds = (records(name) for name in ("gates", "sweep", "bond"))
    keys = {(r['n'], r['t'], r['width']) for r in gates}
    assert len(keys) == 4
    for key in keys:
        def match(rows):
            return [r for r in rows if (r['n'], r['t'], r['width']) == key]
        seq = match(gates)
        assert len(seq) == 11
        assert all(0 <= r['loss'] <= r['cmi'] for r in seq)
        assert seq[-1]['error'] == pytest.approx(match(sweeps)[0]['fitted'], abs=1e-12)
        assert max(r['error'] for r in seq) <= sum(r['defect'] for r in seq)
        for name in ('cmi', 'loss'):
            assert seq[0][name] > 0
        assert match(bonds)[0]['motion'] > 0
@pytest.mark.parametrize("b", [1, 4, 16, 64, 128])
def test_first_order_loss_vs_dirichlet_resolvent(b):
    from scipy.integrate import quad
    from scipy.special import zeta
    def integrand(u):
        def endpoint(m):
            return .5*(1-np.tanh(u/2)/np.tanh((m+.5)*u))
        small = endpoint(b+1)
        large = endpoint(3*b+1)
        return 2*np.sinh(u)*np.log1p(2*(large-small)/(1+2*small))
    theory = quad(integrand, 0, 20/b, epsabs=3e-14)[0]
    row = o.tangent(6*b+2, b)
    assert row['loss'] == pytest.approx(theory, abs=5e-11)
    if b == 128:
        assert (b*b*row['cmi']) == pytest.approx(7*zeta(3)/9, rel=.03)
        assert (b**3*theory) == pytest.approx(zeta(3)*(1-3.**(-3))/4, rel=.04)
