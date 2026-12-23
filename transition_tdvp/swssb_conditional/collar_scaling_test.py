import numpy as np

from .collar_scaling import exact_counts, histograms, jackknife, marginal, measures
from .locality import collar_measures, event, references


def test_histogram_pooling_tracks_each_dimer_orientation_and_wrap():
    words = np.array(
        [
            [0, 1, 0, 0, 1, 0, 1, 0],
            [0, 0, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 0, 1, 0, 0, 1],
            [0, 1, 0, 0, 1, 1, 1, 0],
        ],
        dtype=np.uint8,
    )
    pooled = histograms(words, 7, 2, 2)
    for orientation in (0, 1):
        for batch in (0, 1):
            target = np.zeros(32, dtype=int)
            for row in words[2 * batch : 2 * batch + 2]:
                for center in range(orientation, 8, 2):
                    j = sum(int(row[(center + k - 2) % 8]) << (4 - k) for k in range(5))
                    target[j] += 1
            np.testing.assert_array_equal(
                marginal(pooled[orientation], 1, 0)[batch], target
            )


def test_histogram_loss_agrees_with_exact_collar_and_cluster_jackknife():
    n, a, t = 12, 0.15, 0.5
    p = next(references(n, a, "pairs", [t]))
    ch = event(a, 0.125)
    for r in (0, 1, 2, 3):
        for c in (0, 1):
            hist = exact_counts(n, c, r, p)
            expected = collar_measures(p, n, c, r, a, 0.125)["collar1_loss"]
            pre, loss = measures(hist.copy(), r, ch)[0]
            np.testing.assert_allclose(loss, expected, atol=4e-14)
            raw, corrected, se = jackknife(np.repeat(hist, 8, axis=0), r, ch)
            np.testing.assert_allclose(raw, [pre, loss], atol=1e-14)
            np.testing.assert_allclose(corrected, raw, atol=2e-13)
            assert max(se) < 1e-13
