"""Independent replay, archiving per-segment density error and wall time."""

from .witness import *
from .probe import product
from .driver import check
import json, os
from time import process_time as cpu
from ..physical.measure import rss


def collect(cap, check_old=False):
    path = HERE / "scratch" / f"density{cap}"
    if not check_old:
        path.mkdir(exist_ok=False)
    n = 17
    v = 0.5
    w, a = rails(n, v)
    y = Train(n).A
    e = 0.0
    start = tick()
    proc = cpu()
    rows = []
    for j, (t, h, _) in enumerate(grid(TIMES, 0.025)):
        y, d, k = segment(y, h, w, a, 1e-9, cap)
        e += d
        z = snap(17 + 35 * j)
        c = product(z)
        yy = square(z)
        op = [site.left(b) for b in c]
        r = ref.chain_distance([a @ b for a, b in zip(op, y)], [a @ b for a, b in zip(op, yy)])
        # Atomic checkpoint
        delta = 0.0
        if check_old:
            with np.load(path / f"{j}.npz") as prior:
                delta = ref.chain_distance(y, [prior[f"arr_{m}"] for m in range(n)])
                assert delta < 1e-10 and abs(e - float(prior["error"])) < 1e-10
        else:
            np.savez(path / "tmp.npz", *y, error=e, t=t, h=h, k=k)
            os.replace(path / "tmp.npz", path / f"{j}.npz")
        rows.append(
            dict(
                t=t,
                dt=h,
                k=k,
                increment=d,
                error=e,
                resid=r,
                old_gap=delta,
                rank=max(c.shape[2] for c in y),
            )
        )
        for u in refresh(y, h):
            pass
        print(j, t, d, e, r, tick() - start, flush=True)
        if tick() - start > 405:
            break
    name = HERE / ("density_check.json" if check_old else "density_log.json")
    with name.open("x") as stream:
        json.dump(
            dict(wall=tick() - start, cpu=cpu() - proc, rss=rss(), records=rows), stream, indent=1
        )


if __name__ == "__main__":
    import sys

    check()
    collect(int(sys.argv[1]), "--check" in sys.argv)
