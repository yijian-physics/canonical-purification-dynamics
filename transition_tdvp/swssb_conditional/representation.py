"""Independent root storage controls on the physical spatial order."""

import argparse
import csv
import numpy as np
from .study import OUT, RATES
from .locality import references
from .baseline import pair_train
from ..adaptive_stabilized.scan_tdvp import parity_round
from ..root_only_certified.ring_observer import vector


def run(n, rates):
    times = (0.125, 0.5, 2.0, 8.0)
    rows = []
    for prep in ("uniform", "pairs"):
        for alpha in rates:
            for t, p in zip(times, references(n, alpha, prep, times)):
                ref = np.sqrt(p)
                # One bipartition gives a necessary error floor at rank chi.
                sv = np.linalg.svd(ref.reshape(1 << (n // 2), -1), compute_uv=False)
                for cap in (4, 8, 12, 16, 20, 24, 32):
                    approx = (
                        vector(pair_train(ref, n, cap))
                        if prep == "pairs"
                        else parity_round(ref, n, cap)[0]
                    )
                    rows.append(
                        dict(
                            n=n,
                            prep=prep,
                            alpha=alpha,
                            t=t,
                            cap=cap,
                            single_cut_tail=np.linalg.norm(sv[cap:]),
                            positive_target_tt_svd=np.linalg.norm(ref - approx),
                            negative_norm=np.linalg.norm(np.minimum(0.0, approx)),
                        )
                    )
    with (OUT / f"representation_n{n}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int)
    p.add_argument("--rates", type=float, nargs="+", default=RATES)
    run(**vars(p.parse_args()))
