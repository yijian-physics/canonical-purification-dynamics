"""Offline signed discrepancy from ranked states. Never a certificate."""

from .harness import HERE, now, time, gzip, json, m, drive, direct, make, np, threading
from ..dynamical_markov.spatial_reference import chain_distance
import sys


def run(name, opts):
    n, v = 17, 0.5
    nsteps = n + (2 * n + 1) * len(list(direct.grid(direct.TIMES, 0.025)))
    path = HERE / "ranked" / "scratch" / "s17v0.5"
    assert (path / f"{nsteps - 1}.npz").is_file()
    a = now()
    processor = time.process_time()
    wall = cpu = 0.0
    seq = []
    ctl = make(n, "new", opts)
    wall = now() - a
    cpu = time.process_time() - processor
    status = "unverified"
    peak = 0
    for t, h, clock in [(0.0, 0.0, False), *direct.grid(direct.TIMES, 0.025)]:
        start = now()
        cp = time.process_time()
        ops = direct.schedule(n, v, h, True) if t else direct.initialize(n, True)
        wall += now() - start
        cpu += time.process_time() - cp
        for i, op in enumerate(ops):
            start = now()
            cp = time.process_time()
            drive(ctl, op, 0.0)
            wall += now() - start
            cpu += time.process_time() - cp
            if t and i < len(ops) - 2 * n - 1:
                continue
            with np.load(path / f"{len(seq)}.npz") as obj:
                y = [obj[f"arr_{j}"] for j in range(n)]
            e = chain_distance(ctl.y.tensors, y)
            peak = max(e, peak)
            seq.append(
                dict(
                    t=t,
                    i=i,
                    last=i + 1 == len(ops),
                    op=op.kind,
                    diff=e,
                    elapsed=wall,
                    bond=ctl.a.bond_dimension(),
                    ranked=max(z.shape[-1] for z in y),
                )
            )
            if wall > 180:
                status = "time"
            if now() - a - wall > 420:
                status = "observer"
            if status != "unverified":
                break
        print(name, t, round(wall, 2), len(seq), peak, flush=True)
        if status != "unverified":
            break
    return dict(
        status=status,
        peak=peak,
        n=n,
        v=v,
        options=opts,
        wall=wall,
        cpu=cpu,
        observer=now() - a - wall,
        rss=m.rss(),
        seq=seq,
    )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    name = sys.argv[1]
    options = json.loads((HERE / "policies.json").read_text())[name]
    dest = HERE / f"compare-{name}.json.gz"
    assert not dest.exists()
    result = run(name, options)
    with dest.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(result, allow_nan=False, default=lambda x: x.item()).encode(), mtime=0
            )
        )
