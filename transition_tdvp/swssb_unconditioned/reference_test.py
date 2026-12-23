"""Independent literal small-ring checks for the unrestricted observer."""

from itertools import product

import numpy as np
import pytest
from scipy.linalg import expm

from transition_tdvp.swssb_unconditioned.reference import (
    _mean_event,
    cmi,
    initial,
    populations,
)


def literal_generator(n, alpha):
    """Replace three characters in a physical word for every possible event."""
    choices = (
        ("000",),
        ("001", "010", "100", "111"),
        ("001", "010", "100", "111"),
        ("011", "101", "110"),
        ("001", "010", "100", "111"),
        ("011", "101", "110"),
        ("011", "101", "110"),
        ("001", "010", "100", "111"),
    )
    gen = -n * np.eye(2**n)
    for src in range(2**n):
        word = format(src, f"0{n}b")
        for j in range(n):
            sites = ((j - 1) % n, j, (j + 1) % n)
            triple = "".join(word[k] for k in sites)
            pair = ("00", "10", "10", "00")[int(triple[:2], 2)]
            outputs = choices[int(triple, 2)]
            for updated, rate in (
                (pair + triple[2], 1 - alpha),
                *((out, alpha / len(outputs)) for out in outputs),
            ):
                target = list(word)
                for k, bit in zip(sites, updated):
                    target[k] = bit
                gen[int("".join(target), 2), src] += rate
    return gen


@pytest.mark.parametrize("alpha", [0.0, 0.44, 1.0])
def test_full_generator_including_wrapped_clocks(alpha):
    n = 6
    event = _mean_event(n, alpha)
    actual = n * (event.toarray() - np.eye(2**n))
    np.testing.assert_allclose(actual, literal_generator(n, alpha), atol=4e-15, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=0), 0, atol=4e-15)


@pytest.mark.parametrize("density", [0.5, 0.17, "dimer", "filled", "edges"])
def test_populations_against_dense_exponential_at_unsorted_clocks(density):
    n, alpha = 6, 0.15
    gen = literal_generator(n, alpha)
    start = initial(n, density)
    times = [0.0, 0.125, 0.125, 0.03125, 8.0]
    path = list(populations(n, alpha, times, density))
    assert len(path) == len(times)
    for t, p in zip(times, path):
        assert p.shape == (2**n,) and p.min() >= 0
        np.testing.assert_allclose(p.sum(), 1.0, atol=4e-15, rtol=0)
        np.testing.assert_allclose(p, expm(t * gen) @ start, atol=8e-15, rtol=0)


def test_product_preparations_and_uniform_stationarity():
    n = 6
    np.testing.assert_array_equal(initial(n, "filled"), initial(n, 1.0))
    assert initial(n, "filled")[-1] == 1
    fair = np.full(2**n, 1 / 2**n)
    for law in populations(n, 1.0, [0, 0.05, 0.25, 8]):
        np.testing.assert_allclose(law, fair, atol=2e-15, rtol=0)
    dimer = initial(n, "dimer")
    ids = [int("".join(w), 2) for w in product(("00", "11"), repeat=3)]
    np.testing.assert_array_equal(np.flatnonzero(dimer), ids)
    np.testing.assert_array_equal(dimer[ids], np.full(8, 0.125))
    with pytest.raises(ValueError):
        initial(7, "dimer")


@pytest.mark.parametrize("n", [6, 7, 12])
def test_edge_preparations_agree_on_every_proper_marginal(n):
    fair = initial(n)
    np.testing.assert_array_equal(initial(n, "fair_edges"), fair)
    edges = initial(n, "edges")
    assert edges.min() > 0 and not np.array_equal(edges, fair)
    for site in range(n):
        marginal = edges.reshape((2,) * n).sum(axis=site)
        np.testing.assert_array_equal(marginal, np.full_like(marginal, 2 ** (1 - n)))
    # For any nonempty exterior all three proper entropies are maximal.
    deficit = n * np.log(2) + edges @ np.log(edges)
    for radius in range(n // 2):
        assert cmi(edges, n, 0, radius) == pytest.approx(deficit, abs=2e-14)
        assert cmi(fair, n, 0, radius) == 0.0


@pytest.mark.parametrize("support,radius", [(1, 0), (1, 2), (3, 1), (3, 2)])
def test_ordinary_cmi_from_four_entropies(support, radius):
    n, center = 7, 0
    p = np.random.default_rng(340).random(2**n)
    p[::4] = 0.0
    p /= p.sum()
    a = {(center + j - support // 2) % n for j in range(support)}
    all_sites = set(range(n))
    b = {(j + k) % n for j in a for k in range(-radius, radius + 1)} - a

    def entropy(sites):
        bins = {}
        for i, prob in enumerate(p):
            bits = format(i, f"0{n}b")
            key = "".join(bits[j] for j in sorted(sites))
            bins[key] = bins.get(key, 0.0) + prob
        return -sum(x * np.log(x) for x in bins.values() if x)

    expected = entropy(a | b) + entropy(all_sites - a) - entropy(b) - entropy(all_sites)
    assert cmi(p, n, center, radius, support) == pytest.approx(expected, abs=8e-15)
