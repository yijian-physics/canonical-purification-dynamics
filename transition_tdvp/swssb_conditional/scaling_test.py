"""Independent checks of the large-ring observers."""

import numpy as np
import pytest
from scipy.linalg import expm
from .tensor import ConditionalRing
from .scaling_observer import (
    count_pmf,
    independent_histograms,
    stable_distance,
    witness,
)
from .scaling_reference import Distribution, advance_population, estimate
from ..swssb import swssb_generator


@pytest.mark.parametrize("prep", ["uniform", "pairs"])
def test_continuous_time_count_observer_against_exact_small_chain(prep):
    n, t, alpha = 6, 0.7, 0.3
    x = ConditionalRing(n, 16, prep)
    p = x.dense() ** 2
    model = swssb_generator(n, alpha)
    target = expm(t * model.toarray()) @ p
    counts = np.array([bin(s).count("1") for s in range(1 << n)])
    pmf = np.bincount(counts, weights=target, minlength=n + 1)
    hist = independent_histograms(n, alpha, prep, 24000, 717, [0, t])
    empirical = np.asarray(hist[str(t)]) / 24000
    assert np.linalg.norm(empirical - pmf, 1) < 0.025
    assert witness(np.asarray(hist[str(t)]), pmf) == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(
        count_pmf(x.tensors),
        np.bincount(counts, weights=p, minlength=n + 1),
        atol=5e-15,
    )


def test_population_split_refines_against_continuous_time():
    n, alpha = 6, 0.15
    state = ConditionalRing(n, 64, "pairs")
    initial = state.dense() ** 2
    target = expm(0.1 * swssb_generator(n, alpha).toarray()) @ initial
    for _ in range(20):
        advance_population(state, alpha, 0.005)
    value = state.dense()
    assert np.linalg.norm(value / value.sum() - target) < 2e-7


def test_signed_sampling_sees_opposite_branch_and_matches_deterministic_measure():
    n = 6
    x = ConditionalRing(n, 32, "uniform")
    p = ConditionalRing(n, 32, "uniform")
    x.step(0.05, 0.225, 0)
    x.tensors[-1] = -x.tensors[-1]
    data = estimate(x.tensors, p.tensors, 8192, seed=15)
    exact = np.linalg.norm(
        x.dense() - np.sqrt(np.maximum(p.dense() / p.dense().sum(), 0))
    )
    assert abs(data["estimate"] - exact) < 0.001
    assert stable_distance(x.tensors, p.tensors) == pytest.approx(exact)
    assert stable_distance(x.tensors, x.tensors) < 1e-13
    rng = np.random.default_rng(446)
    dist = Distribution(p.tensors, False)
    words, lp, _, clipped, dead = dist.paths(rng, 1000)
    assert np.all(words.sum(axis=1) % 2 == 1) and not (clipped or dead)
    np.testing.assert_allclose(np.exp(lp), 2 ** (1 - n))


def test_offline_score_accepts_different_physical_site_orders():
    x = ConditionalRing(6, 16, "pairs", layout="natural")
    p = ConditionalRing(6, 16, "pairs", layout="folded")
    result = estimate(
        x.tensors, p.tensors, 256, order_x=np.array(x.order), order_p=np.array(p.order)
    )
    assert result["estimate"] < 1e-14


def test_sequential_laws_reproduce_full_finite_nonuniform_distributions():
    n = 6
    m = 2**n
    bits = ((np.arange(m)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8)
    x = ConditionalRing(n, 16, "uniform")
    p = ConditionalRing(n, 16, "pairs")
    x.step(0.3, 0.2, 1)
    advance_population(p, 0.3, 0.2)
    rng = np.random.default_rng(3818)
    _, lx, sign, _, _ = Distribution(x.tensors, True).paths(rng, m, bits[:, x.order])
    _, lp, _, _, _ = Distribution(p.tensors, False).paths(rng, m, bits[:, p.order])
    np.testing.assert_allclose(sign * np.exp(lx / 2), x.dense(), atol=2e-14)
    np.testing.assert_allclose(np.exp(lp), p.dense() / p.dense().sum(), atol=2e-14)


def test_coarse_parity_observer_against_exact_folded_distribution():
    from .scaling_blocks import parity_count_pmf

    n = 8
    x = ConditionalRing(n, 16, "pairs")
    x.step(0.7, 0.16, 1)
    p = x.dense() ** 2
    bits = (np.arange(2**n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    for w, offset in ((2, 0), (2, 1), (4, 2)):
        blocks = np.roll(bits, -offset, axis=1).reshape(2**n, -1, w)
        count = np.bitwise_xor.reduce(blocks, axis=-1).sum(axis=1)
        exact = np.bincount(count, weights=p, minlength=n // w + 1)
        np.testing.assert_allclose(
            parity_count_pmf(x.tensors, x.order, w, offset), exact, atol=2e-13
        )


def test_reference_preserves_full_precision_snapshot_clock(tmp_path, monkeypatch):
    from . import scaling_reference as observer

    folder = tmp_path / "roots"
    folder.mkdir()
    target = tmp_path / "reference"
    state = ConditionalRing(4, 8, "uniform")
    clock = 0.021035537325123788
    name = f"t{clock:.17g}.npz"
    np.savez(folder / name, *state.tensors, order=state.order)
    monkeypatch.setattr(observer, "OUT", tmp_path)
    observer.run(4, 0.05, "uniform", 8, 0.05, 0.03, folder, 32, target)
    assert (target / name).exists()
    import json

    receipt = next(tmp_path.glob("scaling_reference_*.json"))
    assert [r["t"] for r in json.loads(receipt.read_text())["rows"]] == [clock]


@pytest.mark.parametrize("prep", ["uniform", "pairs"])
def test_signed_linear_tt_checkpoint_restores_charge_labels_and_gauge(tmp_path, prep):
    from .scaling_extend import restore

    state = ConditionalRing(8, 8, prep)
    advance_population(state, 0.15, 0.15)
    saved = tmp_path / "t0.15.npz"
    np.savez(saved, *state.tensors, order=state.order)
    restarted, defect = restore(saved, 8, prep)
    assert defect < 1e-12
    np.testing.assert_equal(restarted.center, state.center)
    for a, b in zip(state.q, restarted.q):
        np.testing.assert_array_equal(a, b)
    advance_population(restarted, 0.15, 0.1)
    advance_population(state, 0.15, 0.1)
    assert stable_distance(state.tensors, restarted.tensors) < 1e-12
