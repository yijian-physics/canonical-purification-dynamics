"""Independent TT Taylor comparison and a block-weighted signed Sylvester enclosure."""

from .weighted import *
from .driver import check, sha
from . import tune
from ..physical.measure import rss
from time import process_time as cpu
import json, gzip, sys


def init():
    y = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1) for _ in range(17)]
    mixed = np.sqrt([0.7, 0.0, 0.0, 0.3]).reshape(1, 4, 1)
    target = y.copy()
    rows = []
    for i in range(17):
        path, status = tune.expose(y, {i: model.X}, -0.5 * np.log(0.4), policy=tune.policy())
        assert status["status"] == "complete"
        for u, t in path[1:]:
            p = -0.5 * np.expm1(-2 * u)
            target[i] = np.sqrt([1.0 - p, 0.0, 0.0, p]).reshape(1, 4, 1)
            rows.append(dict(time=0.0, idx=i, u=u, raw=ref.chain_distance(t, target), radius=0.0))
        y = path[-1][1]
        assert ref.chain_distance(y, snap(i)) < 1e-12
        target[i] = mixed
    return rows


def measure(y, z, e):
    w = product(z)
    assert min(np.linalg.eigvalsh(a)[0] for a in w) > 0
    ops = [site.left(a) for a in w]
    wy = [o @ b for o, b in zip(ops, y)]
    wr = [o @ b for o, b in zip(ops, square(z))]
    d = ref.chain_distance(wy, wr)
    for k in [4, 5, 6]:
        gap, p, s = estimate(z, k)
        gap += 1e-8
        raw = s * d
        radius = p * e
        upper = (raw + radius) / (1 - gap) if gap < 1 else 1.0e3
        if upper < 0.009995:
            break
    return dict(upper=upper, w=k, gap=gap, p=p, s=s, raw=raw, radius=radius, error=e, weighted=d)


def test(cap, name):
    out = HERE / f"{name}.json.gz"
    assert not out.exists()
    a, b = tick(), cpu()
    logs = init()
    for j, (t, h, _) in enumerate(grid(TIMES, 0.025)):
        with np.load(HERE / "scratch" / f"density{cap}" / f"{j}.npz") as f:
            y = [f[f"arr_{l}"] for l in range(17)]
            e = float(f["error"])
            assert t == f["t"] and h == f["h"]
        idx = 17 + 35 * j
        layers = [measure(y, snap(idx), e)]
        for i, x in enumerate(refresh(y, h)):
            layers.append(measure(x, snap(idx + i + 1), e))
        for i, r in enumerate(layers):
            logs.append(dict(time=t, idx=idx + i, **r))
        print(
            j,
            t,
            max(r["upper"] for r in layers),
            max(r["w"] for r in layers),
            tick() - a,
            flush=True,
        )
        if tick() - a >= 400:
            break
    data = dict(wall=tick() - a, cpu=cpu() - b, peak_rss=rss(), cap=cap, logs=logs)
    with out.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(data, allow_nan=False, default=lambda x: x.item()).encode(), mtime=0
            )
        )


if __name__ == "__main__":
    check()
    test(int(sys.argv[1]), sys.argv[2])
