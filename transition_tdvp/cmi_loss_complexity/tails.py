"""Observer-only lower bounds from exact N=9 outgoing Schmidt spectra."""

from .interior import ref, flip, Q, TIMES, VSET, PROBS, unfold, HERE, watchdog, threading, np
from ..dynamical_markov.lift_run import save


def scan():
    records = []
    for v in VSET:
        for t in TIMES:
            a = ref.rho(9, v, t)
            for p in PROBS:
                b = ref.bath_layer(a, p)
                z = ref.root((1 - Q) * b + Q * flip(b, 3, 2))
                tails = []
                for k in (4, 5):
                    s = np.linalg.svd(unfold(z, 9, 0, k), compute_uv=False)
                    tails.append(np.linalg.norm(s[80:]))
                records.append(
                    dict(v=v, t=t, p=p, left=tails[0], right=tails[1], lower=max(tails) - 2e-6)
                )
    save(HERE / "tails.csv", records)


if __name__ == "__main__":
    threading.Thread(target=watchdog, daemon=True).start()
    scan()
