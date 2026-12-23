"""Cache physical core lists for offline grading, sharing repeated exterior and interior factors."""

import hashlib
import math
import sys
from functools import lru_cache

import numpy as np

from ..dynamical_markov.spatial_reference import chain_distance, chain_overlap
from ..noncommuting_drive.protocol import decode
from .design import SIZES, WORK, design, envelope, hash_obj, ref, roots, save
from .large import ROOT_RADIUS, BlockLimit, Observer

FOLDER = WORK / "pool"


def launch(case):
    n, v, p, events = design(case, 5)
    assert v == 0
    r = Observer(n)
    files = []
    ids = {}
    FOLDER.mkdir(exist_ok=True, parents=True)

    def token(x):
        if id(x) not in ids:
            k = hashlib.sha256(
                np.ascontiguousarray(x).tobytes() + str(x.shape).encode()
            ).hexdigest()
            f = FOLDER / (k + ".npy")
            if not f.exists():
                np.save(f, x)
            ids[id(x)] = (k, x)
        return ids[id(x)][0]

    def store():
        files.append([token(x) for x in r.root])

    store()
    out = []
    reason = ""
    for e in events:
        try:
            d = r.bath(e["j"], p) if e["op"] == "bath" else r.kick(e["j"], decode(e["U"]))
        except BlockLimit as err:
            reason = str(err)
            break
        store()
        d.update({k: x for k, x in e.items() if k != "U"})
        d["envelope"] = envelope(p, e["k"])
        assert d["omitted"] <= d["envelope"] + d["omit_radius"]
        out.append(d)
    save(roots(case) / "pool.json.gz", files)
    save(
        ref(case),
        dict(
            n=n,
            v=v,
            p=p,
            D=5,
            schedule=hash_obj(events),
            rows=out,
            observer="clusters",
            radius=ROOT_RADIUS,
            limit=reason,
        ),
    )
    print(case, len(out), out[-1]["omitted"], reason, flush=True)


@lru_cache(2)
def pool(case):
    from .design import read

    return read(roots(case) / "pool.json.gz")


@lru_cache(90)
def get(k):
    return np.load(FOLDER / (k + ".npy"), mmap_mode="r")


def measure(case, i, y, info):
    z = [get(k) for k in pool(case)[i]]
    gap = chain_overlap(y, y).real + 1 - 2 * chain_overlap(y, z).real
    assert gap >= -1e-10
    return (math.sqrt(gap) if gap > 1e-9 else float(chain_distance(y, z))), info["radius"]


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        if spec in ("weak", "half"):
            for n in SIZES[2:]:
                launch(f"{n}b{spec}")
        else:
            launch(spec)
