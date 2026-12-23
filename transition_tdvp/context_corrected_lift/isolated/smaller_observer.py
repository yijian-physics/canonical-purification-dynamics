"""Supplemental exterior compression for the wide, seven-site half-chain observer."""

import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import campaign, inputs


def rows(x, y, n, w):
    k = w // 2

    def common(a, b):
        u, s, _ = np.linalg.svd(np.vstack((a, b)), full_matrices=False)
        r = np.count_nonzero(s > 1.0e-14)
        assert np.linalg.norm(s[r:]) < 1.0e-13
        return np.vsplit(u[:, :r] * s[:r], 2)

    p, q = [inputs.join.bridge.unfold(a, n, k) for a in (x, y)]
    (a, b), (c, d) = [common(*pair) for pair in zip(p, q)]
    l, r = inputs.join.bridge.flip(k)
    s, t = inputs.join.bridge.WEIGHTS
    X = np.kron(a, c)
    return X, np.kron(b, d), s * X + t * np.kron(a[l], c[r])


original = inputs.bridge_rows


def safe(x, y, n, w):
    return rows(x, y, n, w) if n == 7 and w == 6 else original(x, y, n, w)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    campaign.threading.Thread(target=campaign.old.watchdog, daemon=True).start()
    with patch.object(inputs, "bridge_rows", safe):
        for i, (row, seed) in enumerate(campaign.inventory()):
            if row[0] != 14 or row[1] != 0:
                continue
            path = out / "data" / (campaign.old.label(*row) + ".json.gz")
            if path.exists():
                continue
            r = campaign.trial(row, seed, campaign.identity(), reverse=i % 2)
            r["observer_source"] = campaign.old.sha(Path(__file__).read_bytes())
            campaign.old.write(path, r)
            print(i, row, r["rss"], flush=True)
