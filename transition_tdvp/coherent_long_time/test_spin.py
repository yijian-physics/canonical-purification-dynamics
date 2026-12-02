import numpy as np
import pytest
from ..coherent import spin_interval_xbasis
from .spin import channel, enclosure, evaluate, physical_basis, stationary_root
from .spin_spectrum import grouped_bounds
from .spin_strip import strip_bounds
from .spin_gram import gram_solve
from .spin_positive import select


def dense(a):
    z = a[0][0]
    for core in a[1:]:
        z = (z @ core.reshape(core.shape[0], -1)).reshape(-1, core.shape[-1])
    n = len(a)
    return (
        z.reshape((2, 2) * n)
        .transpose(*range(0, 2 * n, 2), *range(1, 2 * n, 2))
        .reshape(2**n, 2**n)
    )


@pytest.mark.parametrize("n,t", [(3, 0.08), (4, 0.5), (6, 1.1), (8, 2.0)])
def test_endpoint_channel_and_frame_bounds(n, t):
    rho = spin_interval_xbasis(n, t)
    d = 1 << n
    B = d * rho
    assert np.allclose(np.sqrt(d) * dense(channel(n, t)), B, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        np.sqrt(d) * dense(channel(n, t, True)), B - np.eye(d), atol=1e-13, rtol=0
    )
    lo, hi = np.linalg.eigvalsh(B)[[0, -1]]
    for a, b in (enclosure(n, t)[:2], grouped_bounds(n, t), strip_bounds(n, t)):
        assert a <= lo + 1e-11 and b >= hi - 1e-11


@pytest.mark.parametrize("spectral", ["basic", "grouped", "strip"])
def test_signed_mpo_error_bound_after_truncation(spectral):
    n, t = 5, 0.65
    x = evaluate(n, t, 12, 4, spectral=spectral)
    y = dense(physical_basis(x.cores))
    v, u = np.linalg.eigh(spin_interval_xbasis(n, t))
    assert np.linalg.norm(y - (u * np.sqrt(v)) @ u.T) <= x.audit["cp_bound"] + 2e-12
    np.testing.assert_allclose(y, y.conj().T, atol=1e-13)
    assert np.linalg.norm(y) == pytest.approx(1.0, abs=2e-12)


@pytest.mark.parametrize("window", [1.0, 0.55])
def test_positive_factor_verifier_even_when_proposal_window_is_wrong(window):
    n, t = 5, 0.5
    g = gram_solve(n, t, degree=12, cap=4, verify_cap=5, window=window)
    y = dense(physical_basis(g.cores()))
    lam, v = np.linalg.eigh(spin_interval_xbasis(n, t))
    assert np.linalg.eigvalsh(y)[0] >= -1e-14
    assert np.linalg.norm(y) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(y - (v * np.sqrt(lam)) @ v.T) <= g.audit["cp_bound"] + 2e-12
    assert g.audit["negative"] == 0


def test_identity_is_dyadic_for_even_n_and_accounts_for_odd_scaling():
    from fractions import Fraction

    for n in (5, 6):
        xs, b = stationary_root(n, 32.0)
        a = np.prod([Fraction(float(z[0, 0, 0])) for z in xs])
        if n % 2:
            assert abs(float(2**n * a * a - 1)) < b
        else:
            assert 2**n * a * a == 1
        assert 0 < b < 1e-12


def test_time_zero_and_no_reference_in_native(monkeypatch):
    import transition_tdvp.coherent as source

    def no_reference(*args, **kwargs):
        raise AssertionError("reference called")

    monkeypatch.setattr(source, "spin_interval_xbasis", no_reference)
    x, rec = select(4096, 0.0, target=1e-4)
    assert len(x) == 4096 and rec["cp_bound"] == 0
    x, rec = select(16, 4.0, target=0.001, require_positive=True)
    assert rec["status"] == "pass" and len(x) == 16
    g = gram_solve(8, 1.0, degree=8, cap=4, verify_cap=4)
    assert len(g.factor) == 8 and g.audit["negative"] == 0
