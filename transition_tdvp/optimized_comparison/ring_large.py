"""Independent large-ring sign-sensitive translation bound and direct N20 replay."""

import gzip
import json
import numpy as np
from ..root_only_certified.ring_native import fetch
from ..root_only_certified.ring_observer import vector
from ..spcg_galerkin_scaling.ring_reference import references
from .ring_runs import OUT
from .comparison import write


def translation_lower(x):
    """||X-TX||/2. Sum positive squared differences using a local QR, also near the exact vacuum."""
    squared = 0.0
    for last in (0, 1):
        # Condition on the last physical bit. Construct the difference of the two
        # open chains before taking its norm so overlaps close to one do not cancel.
        l = x.a[0][0]
        r = np.stack([x.a[0][0, last] @ x.a[1][:, s] for s in range(2)])
        carry = np.concatenate([l, -r], axis=1)
        for j in range(1, x.n - 1):
            A = x.a[j]
            B = x.a[j + 1]
            m = A.shape[0]
            left = (carry[:, :m] @ A.reshape(m, -1)).reshape(-1, 2, A.shape[-1])
            right = (carry[:, m:] @ B.reshape(B.shape[0], -1)).reshape(
                -1, 2, B.shape[-1]
            )
            panel = np.concatenate([left, right], axis=2).reshape(
                -1, A.shape[-1] + B.shape[-1]
            )
            carry = np.linalg.qr(panel, mode="r")
        tail = np.r_[x.a[-1][:, last, 0], 1.0]
        squared += np.linalg.norm(carry @ tail) ** 2
    return float(0.5 * np.sqrt(squared))


def main():
    rows = []
    for path in sorted(OUT.glob("large_*.json.gz")):
        with gzip.open(path, "rt") as f:
            q = json.load(f)
        c = q["case"]
        n = c["n"]
        with np.load(path.with_name(path.name.replace(".json.gz", ".npz"))) as bundle:
            times = bundle["times"]
            ids = bundle["indices"]
            ref = references(n, c["alpha"], "uniform", times) if n <= 20 else None
            for t, i in zip(times, ids):
                x = fetch(bundle, i, n)
                bound = translation_lower(x)
                actual = None
                density = None
                if ref is not None:
                    p = next(ref)
                    a = vector(x)
                    actual = float(np.linalg.norm(a - np.sqrt(np.maximum(p, 0))))
                    density = float(np.linalg.norm(a * a - p, 1))
                    if bound > actual + 1e-9:
                        raise ValueError("symmetry floor above direct error")
                rows.append(
                    dict(
                        case=path.name[:-8],
                        n=n,
                        arm=c["arm"],
                        t=t,
                        bond=x.bond,
                        translation_lower=bound,
                        signed_lower=actual if actual is not None else bound,
                        signed_upper=actual if actual is not None else 2.0000000001,
                        density_l1=density,
                    )
                )
    write("ring_large.csv", rows)


if __name__ == "__main__":
    main()
