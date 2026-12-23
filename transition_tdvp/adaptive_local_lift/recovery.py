"""Supplementary LAPACK fallback on the failed uncoupled scalability run."""

import argparse, threading
from unittest.mock import patch
import numpy as np
from scipy.linalg import svd
from .connected import watchdog, DATA, save, load, digest
from .replay import launch


def main():
    threading.Thread(target=watchdog, daemon=True).start()
    orig = np.linalg.svd
    retry = []

    def fallback(a, *args, **kw):
        try:
            return orig(a, *args, **kw)
        except np.linalg.LinAlgError:
            assert a.ndim == 2 and np.isfinite(a).all()
            retry.append(a.shape)
            return svd(a, *args, lapack_driver="gesvd", **kw)

    with patch.object(np.linalg, "svd", fallback):
        launch(
            argparse.Namespace(
                n=65,
                v=0.0,
                arm="new",
                group="extra",
                tag="svd",
                rotated=False,
                dense=False,
                dt=0.05,
                end=1.2,
            )
        )
    path = DATA / "extra/svd.json.gz"
    data = load(path)
    data.update(recovered=retry, recovery=digest(__file__))
    save(path, data)
    print(retry)


if __name__ == "__main__":
    main()
