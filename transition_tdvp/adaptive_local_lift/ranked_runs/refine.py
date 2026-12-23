"""A posteriori check for the ambiguous 17-site spin checkpoint.

Compare to larger local extrapolants using the same full-generator Taylor
density as the first weighted certificate. Only the observer changes.
"""

from pathlib import Path
from time import perf_counter
import threading
import numpy as np

from ...rank_controlled_siip.reference import sharper, coupled
from .early import ref, protocol, layer, cross

T = 0.12


def trial(t, left, right, tol, ceiling=20):
    model = coupled.Observer(t, exponent=0.5)
    proposal = model.prediction(model.pattern(8), left, right, tol)
    model.clear()
    return coupled.truncate(proposal, 1.0e-10, ceiling=ceiling)[0]


def check(t, pairs):
    start = perf_counter()
    a, info = coupled.taylor(8, t, budget=1e-13, tol=1e-14)
    old = trial(t, 2, 2, 1.0e-8)
    w = coupled.fit(8, t, 0.25, 1.0e-5, 1.0e-6)
    for left, right, tol in pairs:
        z = trial(t, left, right, tol)
        sign = coupled.chain_distance(z, coupled.square(w))
        err, cut = coupled.truncate(sharper.difference(a, coupled.square(z)), 1.0e-13, ceiling=96)
        weighted = sharper.trace_upper(err)
        delta = (
            np.sqrt(256 * (info["tail"] + info["rounding"] + cut) + weighted)
            + (1 + np.sqrt(2)) * sign
        )
        gap = coupled.chain_distance(z, old)
        row = dict(
            t=t,
            left=left,
            right=right,
            tol=tol,
            **info,
            sign=sign,
            weighted=weighted,
            cut=cut,
            delta=delta,
            gap=gap,
            total=gap + delta,
            rss_mib=protocol.rss(),
            cumulative_s=perf_counter() - start,
        )
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    layer.threads()
    threading.Thread(target=cross.watchdog, daemon=True).start()
    cases = [(2, 2, 1.0e-8), (3, 2, 1.0e-8), (3, 2, 1.0e-9)]
    protocol.save(Path(__file__).with_name("refine.csv"), list(check(T, cases)))
