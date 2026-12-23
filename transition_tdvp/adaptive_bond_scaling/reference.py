"""Full driven small-system references and separate unitary-only root propagation."""

import sys

import numpy as np
from scipy import sparse

from ..noncommuting_drive.observer import ROOT_RADIUS, WIDTHS, Observer
from ..noncommuting_drive.protocol import decode
from .design import P, T, design, envelope, hash_obj, ref, roots, save


def exact(case, D):
    n, v, p, events = design(case, D)
    loc = roots(case)
    loc.mkdir(parents=True, exist_ok=True)

    def store(i):
        np.save(loc / f"{i}.npy", r.root)

    r = Observer(n, v, T)
    sigma = r.root.copy()
    store(0)
    rows = []
    for e in events:
        j = e["j"]
        if e["op"] == "kick":
            g = decode(e["U"])
            U = sparse.kron(
                sparse.kron(sparse.eye(2**j), g), sparse.eye(2 ** (n - j - 3)), format="csr"
            )[r.even][:, r.even]
            sigma = U @ sigma @ U.getH()
            info = r.kick(j, g)
        else:
            if case.endswith("split") and e["k"] % 16 == 1:
                expected = (1 - P["merged"]) * r.rho + P["merged"] * r.rho[r.flips[j]]
            info = r.bath(j, p)
            if case.endswith("split") and e["k"] % 16 == 0:
                info["endpoint_density_gap"] = float(np.linalg.norm(expected - r.rho))
                assert info["endpoint_density_gap"] < 1e-12
                for w in WIDTHS:
                    info[f"group_L{w}"] = rows[-15][f"cmi_before{w}"] - info[f"cmi_after{w}"]
        gap = float(np.linalg.norm(sigma - r.root))
        bound = envelope(p, e["k"])
        assert gap <= bound + 2 * ROOT_RADIUS
        rows.append(
            dict(
                **{k: x for k, x in e.items() if k != "U"},
                **info,
                omitted=gap,
                omit_radius=2 * ROOT_RADIUS,
                envelope=bound,
            )
        )
        store(e["event"])
    save(
        ref(case),
        dict(
            n=n,
            v=v,
            p=p,
            D=D,
            schedule=hash_obj(events),
            rows=rows,
            observer="physical",
            radius=ROOT_RADIUS,
        ),
    )
    print(
        case,
        D,
        "omitted",
        round(gap, 8),
        "max L",
        max(max(r["L4"], r["L6"]) for r in rows if r["op"] == "bath"),
        flush=True,
    )


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, depth = spec.split(":")
        exact(name, int(depth))
