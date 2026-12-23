"""Offline, signed all-sector measurements. Timed traces are closed first."""

import sys

import numpy as np

from ..multilayer_scaling.config import sha
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import digest, load
from .design import DATA, WORK, design, grade, log, path, read, ref, roots, save


def dense(y, target):
    n = len(y)
    x = np.arange(2 ** (n - 1))
    even = np.sort(x ^ (x << 1))
    if n <= 11:
        a = matrix(y)
        a[np.ix_(even, even)] -= target
        return float(np.linalg.norm(a))
    # Build the paired physical matrix in slabs; do not project away parity leakage.
    assert n == 13
    k = 6
    a = b = np.ones((1, 1), complex)
    for t in y[:k]:
        a = (a @ t.reshape(len(t), -1)).reshape(-1, t.shape[-1])
    for t in y[: k - 1 : -1]:
        b = (t.reshape(-1, t.shape[-1]) @ b).reshape(len(t), -1)

    def unpack(u, l):
        return (
            u.reshape((2,) * (2 * l) + (-1,))
            .transpose(*range(0, 2 * l, 2), *range(1, 2 * l, 2), 2 * l)
            .reshape(2**l, 2**l, -1)
        )

    a = unpack(a, k)
    b = unpack(b.T, n - k).reshape(-1, len(b)).T
    total = 0.0
    d = 2 ** (n - k)
    for i in range(len(a)):
        slab = (a[i] @ b).reshape(len(a), d, d).transpose(1, 0, 2).reshape(d, -1)
        ind = np.flatnonzero(even // d == i)
        slab[np.ix_(even[ind] % d, even)] -= target[ind]
        total += np.vdot(slab, slab).real
    return float(np.sqrt(total))


def score(tag):
    case, ds, key, rep = tag.split("-")
    assert int(rep) >= 1
    if grade(tag).exists() or not ref(case).exists():
        return
    n, v, p, events = design(case, int(ds))
    info = read(ref(case))
    s = read(log(tag))
    if not case.endswith("bulk") and len(info["rows"]) < sum("output" in x for x in s["calls"]):
        return
    final = []
    if case.endswith("weakbulk"):
        from ..dynamical_markov.spatial_reference import chain_distance
        from ..noncommuting_drive.protocol import decode
        from ..noncommuting_drive.worker import paired
        from .design import envelope

        sigma = load(path(case))
        shift = 0.0
        for e in events:
            if e["op"] == "kick":
                sigma, meta = paired(sigma, e["j"], decode(e["U"]), 1.0e-11)
                shift += 2 * np.sqrt(meta["discard"]) + 1.0e-11
        assert shift < 1.0e-8
    for i in range(-1, len(s["calls"]) + 1):
        a = s["calls"][i - 1] if i > 0 else None
        if i > 0 and "output" not in a:
            break
        y = load(path(case) if i < 0 else WORK / "snap" / tag / f"{i}.npz")
        h = digest(y)
        assert h == (a["output"] if a else s["input" if i < 0 else "entered"])
        radius = info["radius"]
        if i > len(info["rows"]):
            if not case.endswith("weakbulk"):
                break
            assert i >= 40 and all(e["op"] == "bath" for e in events[i:])
            raw = float(chain_distance(y, sigma))
            radius += envelope(p, a["k"]) + float(shift)
        elif info["observer"] == "clusters":
            from .clusters import measure

            raw, radius = measure(case, max(i, 0), y, info)
        else:
            raw = dense(y, np.load(roots(case) / f"{max(i, 0)}.npy", mmap_mode="r"))
        final.append(dict(event=i, digest=h, **assess(raw, radius)))
    save(grade(tag), dict(run=sha(log(tag)), states=final))
    print(
        tag,
        len(final) - 2,
        s["stop"],
        round(100 * max(x["upper"] for x in final), 5),
        next((x["event"] for x in final if x["point"] != "pass"), "-"),
        flush=True,
    )


if __name__ == "__main__":
    for pattern in sys.argv[1:] or ["*"]:
        for f in sorted((DATA / "runs").glob(pattern + "-1.json.gz")):
            score(f.name.split(".")[0])
