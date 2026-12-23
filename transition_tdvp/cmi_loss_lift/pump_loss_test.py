"""Finite-density and path-resolvent checks for the pump information loss."""

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import entr

from transition_tdvp.cmi_loss_lift.pump_loss import diagnose, leading_coefficients


def laplacian(n):
    differences = np.diff(np.eye(n), axis=0)
    return differences.T @ differences


def entropy(h, keep):
    v = np.linalg.eigvalsh(h[np.ix_(keep, keep)]).clip(0, 1)
    return (entr(v) + entr(1-v)).sum()


@pytest.mark.parametrize("j,b", [(0, 0), (0, 2), (1, 2), (8, 3), (16, 0), (16, 4)])
@pytest.mark.parametrize("t,h", [(0.125, 0.125), (1, 1), (4, 0.125), (8, 1)])
def test_against_four_entropies(t, h, j, b):
    n = 18
    holes = expm(-t*laplacian(n))
    vector = np.eye(n)[j] - np.eye(n)[j+1]
    damping = expm(-0.5*h*np.outer(vector, vector))
    after = damping @ holes @ damping
    all_sites = np.arange(n)
    w = np.arange(max(0, j-b), min(n, j+b+2))
    rest = np.delete(all_sites, [j, j+1])
    buffer = np.intersect1d(w, rest)

    def cmi(q):
        return (entropy(q, w) - entropy(q, buffer)
                + entropy(q, rest) - entropy(q, all_sites))

    data = diagnose(n, t, j, b, exposure=h)
    assert data["cmi"] == pytest.approx(cmi(holes), abs=5e-12)
    assert data["loss"] == pytest.approx(cmi(holes) - cmi(after), abs=5e-12)
    assert data["occupation_gain"] == pytest.approx(np.trace(holes-after), abs=1e-13)


@pytest.mark.parametrize("ell, m", [(6, 2), (7, 5), (20, 8)])
def test_neumann_and_odd_defects(ell, m):
    kappa = 0.225
    z = 2*np.cosh(kappa) - 2
    a = m + 0.5
    sh, ch = np.sinh, np.cosh
    for edge in (True, False):
        n = ell if edge else 2*ell
        j = 0 if edge else ell-1
        w = np.arange(m) if edge else np.arange(ell-m, ell+m)
        system = laplacian(n) + z*np.eye(n)
        u = np.eye(n)[j] - np.eye(n)[j+1]
        diff = u @ np.linalg.solve(system, u) / 2
        diff -= u[w] @ np.linalg.solve(system[np.ix_(w, w)], u[w]) / 2
        if edge:
            factor = (ch(kappa/2)-ch(1.5*kappa))**2/2
            expected = factor*ch((ell-a)*kappa)/(sh(kappa)*sh(ell*kappa)*ch(a*kappa))
        else:
            expected = sh(kappa/2)**2*ch((ell-a)*kappa)/(sh(kappa)*ch(ell*kappa)*sh(a*kappa))
        assert diff == pytest.approx(expected, abs=5e-15)


def test_zero_loss_and_validation():
    assert diagnose(12, 1, 3, 12)["loss"] == 0
    assert diagnose(12, 1, 3, 2, exposure=0)["loss"] == 0
    with pytest.raises(ValueError):
        diagnose(12, 1, 12, 1)


def test_refined_quadrature():
    with Path(__file__).with_name("results").joinpath("pump_loss.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 944
    for d in data:
        assert 0 < float(d["loss"]) <= float(d["cmi"])
        assert float(d["loss_shift"]) < 1e-9*float(d["loss"])
        assert float(d["cmi_shift"]) < 1e-9*float(d["cmi"])


@pytest.mark.parametrize("position", ["edge", "bulk"])
@pytest.mark.parametrize("small_exterior", [False, True])
def test_aspect_dependent_coefficients(position, small_exterior):
    # Compare both near-complete windows and windows far from the chain ends.
    edge = position == "edge"
    previous = np.inf
    for b in (64, 128, 256):
        m = b+2 if edge else b+1
        width = m if edge else 2*m
        n = width + (1 if edge else 2) if small_exterior else 2048
        data = diagnose(n, 1, 0 if edge else n//2-1, b)
        cmi, loss = leading_coefficients(1, 0.125, position, n/width)
        relative = max(abs(m**2*data["cmi"]/cmi-1),
                       abs(m**(5 if edge else 3)*data["loss"]/loss-1))
        assert relative < previous
        previous = relative
    assert previous < 0.02


def test_split_prefix_gradient_representation():
    """Check the proposed sweep argument's identities in varying clock orders."""
    n = 24
    rng = np.random.default_rng(927)
    d = -np.diff(np.eye(n), axis=0)
    k = d @ d.T
    identity = np.eye(n-1)
    a = np.linalg.solve(k, identity-expm(-k))
    holes = expm(-d.T@d)
    for order in (np.arange(n-1), np.arange(n-2, -1, -1), rng.permutation(n-1)):
        for j in order:
            h = rng.uniform(0, 0.25)
            r = np.eye(n) + 0.5*np.expm1(-h)*np.outer(d[j], d[j])
            holes = r @ holes @ r
            q = identity + 0.5*np.expm1(-h)*np.outer(identity[j], k[j])
            a = q @ a @ q.T - 0.5*np.expm1(-2*h)*np.outer(identity[j], identity[j])
            particles = np.eye(n)-holes
            np.testing.assert_allclose(particles, d.T@a@d, atol=2e-14, rtol=0)
            shift = 1/n**2
            y = np.linalg.solve(a@k+shift*identity, identity[j])
            x = np.linalg.solve(particles+shift*np.eye(n), d[j])
            np.testing.assert_allclose(d.T@y, x, atol=1e-12, rtol=0)
