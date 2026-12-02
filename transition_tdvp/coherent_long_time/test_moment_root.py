from fractions import Fraction as F
import numpy as np
import pytest
from .moment_root import all_later, choose, hermite, identity_lower
from .replica import SpinClocks, decay_brackets, spectral_moments
from ..coherent import make_s120


def dense(cores):
    n = len(cores)
    z = cores[0][0]
    for a in cores[1:]:
        z = (z @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[-1])
    return (
        z.reshape((2,) * (2 * n))
        .transpose(list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2)))
        .reshape(2**n, -1)
    )


def direct_lindblad(n, t):
    model = make_s120(n)
    d = 2**n
    from scipy.linalg import expm

    basis = np.eye(d * d)
    L = np.column_stack([model.rhs(v.reshape(d, d)).ravel() for v in basis])
    return (expm(t * L) @ model.initial_density.ravel()).reshape(d, d)


@pytest.mark.parametrize("n,t", [(2, 0.15), (3, 0.4), (3, 1.25)])
def test_channel_spectrum_and_signed_bound(n, t):
    chart = SpinClocks(n).advance(F(str(t)) / 2).advance(F(str(t)) / 2)
    r, cm = choose(chart, target=1e-12, max_nodes=2)
    a = direct_lindblad(n, t)
    v, U = np.linalg.eigh(a)
    root = (U * np.sqrt(v)) @ U.T
    x = dense(r.cores("z"))
    d = 2**n
    assert np.linalg.eigvalsh(x)[0] >= -1e-14
    assert abs(np.linalg.norm(x) - 1) < 5e-13
    assert np.linalg.norm(x - root) <= float(r.bound) + 1e-12
    assert (
        float(identity_lower(cm))
        <= np.linalg.norm(root - np.eye(d) / np.sqrt(d)) + 1e-12
    )
    for k, (lo, hi) in enumerate(cm):
        value = np.mean((d * v - 1) ** k)
        assert (
            float(lo) - 1e-11 * max(1, abs(value))
            <= value
            <= float(hi) + 1e-11 * max(1, abs(value))
        )


def test_enclosure_and_rank_opening():
    n = 5
    chart = SpinClocks(n)
    r, cm = spectral_moments(chart, 6)
    for k, (lo, hi) in enumerate(r):
        assert lo <= F(1 if k == 0 else 2 ** (n * (k - 1))) <= hi
    assert decay_brackets(F(0), 80) == (1 << 80, 1 << 80)
    with pytest.raises(ValueError):
        chart.advance(-0.1)


def test_taylor_bound_applies_at_all_later_times():
    n = 3
    _, cm = spectral_moments(SpinClocks(n, 1), 8)
    c = [1, 0.5, -0.125, 0.0625]
    for t in (1.0, 1.2, 2.5, 5.0):
        v = np.linalg.eigvalsh(direct_lindblad(n, t)) * 2**n
        y = np.polynomial.polynomial.polyval(v - 1, c)
        y /= np.sqrt(np.mean(y * y))
        assert (
            np.sqrt(np.mean((y - np.sqrt(v)) ** 2))
            <= float(all_later(None, cm, 3)) + 1e-13
        )


def test_interpolation_and_full_half_line_sign():
    ns = (F(1, 2), F(3, 2))
    p = hermite(ns)
    for a in ns:
        assert sum(c * (a * a) ** j for j, c in enumerate(p)) == a
    grid = np.r_[0, np.geomspace(1e-12, 1e3, 300)]
    assert (
        np.min(
            np.polynomial.polynomial.polyval(grid, [float(c) for c in p])
            - np.sqrt(grid)
        )
        >= -1e-12
    )


def test_rational_replica_moments_enclose_exact_independent_matrix_powers():
    from .replica import moment

    n = 3
    d = 1 << n
    bits = 52
    q = F(3, 4)
    basis = [[2 * ((w >> j) & 1) - 1 for j in range(n)] for w in range(d)]
    b = np.empty((d, d), dtype=object)
    for i, s in enumerate(basis):
        for j, v in enumerate(basis):
            dif = [0] + [(a - c) // 2 for a, c in zip(s, v)] + [0]
            b[i, j] = q ** sum((a + c) ** 2 for a, c in zip(dif, dif[1:]))
    for k in (2, 3, 4, 6):
        actual = np.trace(np.linalg.matrix_power(b, k)) / d
        args = n, k, int(q * (1 << bits)), bits
        assert moment(*args, False) <= actual <= moment(*args, True)


def test_binary_export_and_archive_are_the_signed_root_being_checked(tmp_path):
    from .moment_export import save, load
    from ..coherent import spin_interval_xbasis

    r, _ = choose(SpinClocks(5).advance(".5").advance(".75"), target=1e-7)
    path = tmp_path / "root.npz"
    cores, up, extra = save(path, r)
    x = dense(load(path))
    reference = spin_interval_xbasis(5, 1.25)
    v, u = np.linalg.eigh(reference)
    root = (u * np.sqrt(v)) @ u.T
    np.testing.assert_array_equal(x, dense(cores))
    assert np.linalg.norm(x - root) <= float(up) + 1e-15
    assert 0 < extra < F(1, 10**11)


def test_rank_opening_and_mixed_clock_validation():
    root, _ = choose(SpinClocks(80))
    assert root.bound == 0 and np.array_equal(root.cores()[0].ravel(), [1, 0, 0, 0])
    with pytest.raises(ValueError):
        SpinClocks(0)
