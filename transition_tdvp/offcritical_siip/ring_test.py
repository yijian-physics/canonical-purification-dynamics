import numpy as np
import pytest

from ..root_only_certified import ring_tt as tt
from ..root_only_certified.ring_observer import vector
from ..scalable_siip.ring import Config, step
from ..swssb import swssb_generator
from .ring_counts import sample_counts, tensor_counts, triple_kernel, witnessed
from .ring_ranks import thresholds


@pytest.mark.parametrize("alpha", [0.15, 0.30, 0.80])
def test_count_sampler_uses_the_continuous_time_generator(alpha):
    n = 4
    gen = np.zeros((1 << n, 1 << n))
    kernel = triple_kernel(alpha)
    np.testing.assert_allclose(kernel.sum(axis=0), 1.0)
    for word in range(1 << n):
        for j in range(n):
            masks = [1 << (n - 1 - k % n) for k in (j - 1, j, j + 1)]
            old = sum(int(bool(word & mask)) * (4 >> i) for i, mask in enumerate(masks))
            for new, weight in enumerate(kernel[:, old]):
                flip = sum(
                    mask for i, mask in enumerate(masks) if (old ^ new) & (4 >> i)
                )
                gen[word ^ flip, word] += weight
            gen[word, word] -= 1
    np.testing.assert_allclose(gen, swssb_generator(n, alpha).toarray(), atol=2e-15)
    counts = sample_counts(n, alpha, 0.1, 512, 453)
    assert counts.sum() == 512 and not counts[::2].any()


def test_tensor_count_marginal_and_projection():
    n = 6
    x, _, _ = step(tt.uniform(n), None, 0.1, Config(n=n, cap=4, work=6, order=2))
    v = vector(x)
    words = np.array([bin(i).count("1") for i in range(len(v))])
    measured = tensor_counts(x)
    np.testing.assert_allclose(measured, np.bincount(words, weights=v * v), atol=3e-14)
    obs = np.zeros(n + 1, dtype=int)
    obs[1] = 100000
    _, lower, _ = witnessed(obs, measured, 0.01)
    assert 0 < lower <= np.linalg.norm(np.sqrt(measured) - np.sqrt(obs / obs.sum()))


def test_spatial_rank_bounds_and_ttsvd_witness():
    spectra = [np.array([np.sqrt(0.99), 0.1])] * 3
    assert thresholds(spectra, {}, 0.11) == (1, 2)
    assert thresholds(spectra, {"1": {"odd_ttsvd": 0.101}}, 0.11) == (1, 1)
