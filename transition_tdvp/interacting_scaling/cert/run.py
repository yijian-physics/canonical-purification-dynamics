"""Every-factor split and continuous posterior enclosure on the seventeen-site lift."""

import gzip, json, sys, threading, time
import numpy as np
from .score import HERE, direct, now, m, drive, make, compress, evaluate, Train, refresh, ref
from ..harness import metrics
from ..ranked.driver import sha

D = HERE / "cert"
# Charge the common physical reference in full, rounded up to centiseconds.
BASE = float(np.ceil(np.loadtxt(HERE / "ranked/density48.txt")[-1, -1] * 100) / 100)


def run():
    n = 17
    v = 0.5
    log = []
    begin = now()
    proc = time.process_time()
    wall = cpu = 0.0
    opts = json.loads((HERE / "policies.json").read_text())["new"]
    a = now()
    b = time.process_time()
    ctl = make(n, "new", opts)
    mesh = list(direct.grid(direct.TIMES, 0.025))
    wall += now() - a
    cpu += time.process_time() - b
    q = Train(n, tol=1.0e-10, cap=48)
    vac = np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1)
    p = np.sqrt([0.7, 0.0, 0.0, 0.3]).reshape(1, 4, 1)
    target = [vac] * n
    split = peak = 0.0
    status = "complete"
    for j, (t, h, anchor) in enumerate([(0.0, 0.0, False)] + mesh, -1):
        start = now()
        b = time.process_time()
        ops = direct.initialize(n, True) if j < 0 else direct.schedule(n, v, h, True)
        wall += now() - start
        cpu += time.process_time() - b
        if j >= 0:
            with np.load(HERE / "ranked" / "scratch" / "density48" / f"{j}.npz") as f:
                y = [f[f"arr_{l}"] for l in range(n)]
                err = float(f["error"])
                assert t == f["t"] and h == f["h"]
            states = refresh(y, h)
        for i, op in enumerate(ops):
            before = ctl.a.center
            a = now()
            b = time.process_time()
            drive(ctl, op)
            secs = now() - a
            wall += secs
            cpu += time.process_time() - b
            row = metrics(ctl, op, before)
            row.update(
                t=t, h=h, i=i, clock=anchor and i == len(ops) - 1, elapsed=wall, seconds=secs
            )
            endspin = i == len(ops) - 2 * n - 1
            if j < 0:
                target[i] = p
                split = ref.chain_distance(ctl.y.tensors, target) + 2e-6
            else:
                q.step(op)
                # Exact conjugations transport the previous distance isometrically.
                # Pay the actual projection displacement and both roundoffs.
                if not row["mix"]:
                    split += row["cut"] + row["defect"] + 1.0e-11
                if row["mix"] or endspin:
                    refs = [(q.A, q.error)]
                    if endspin:
                        refs.append((y, err))
                    elif op.kind in ("xnoise", "znoise"):
                        refs.append((next(states), err))
                    z, cost = compress(ctl, 12 if 0.23 <= t <= 0.66 else 8)
                    cert = evaluate(z, refs, cost)
                    row["cert"] = cert
                    row["err"] = [e for _, e in refs]
                    split = cert["upper"][0]
                    if len(refs) > 1:
                        row["continuous"] = cert["upper"][1]
            row["split"] = split
            peak = max(peak, split, row.get("continuous", 0))
            log.append(row)
            if peak >= 0.01:
                status = "inconclusive"
            if wall >= 180:
                status = "time"
            if now() - begin - wall + BASE >= 420:
                status = "observer"
            if status != "complete":
                break
        print(
            j,
            t,
            i,
            round(peak, 8),
            round(wall, 2),
            round(now() - begin - wall, 2),
            round(m.rss(), 2),
            status,
            flush=True,
        )
        if status != "complete":
            break
    return dict(
        n=n,
        v=v,
        status=status,
        peak=peak,
        seq=log,
        rss=m.rss(),
        wall=wall,
        cpu=cpu,
        observer=now() - begin - wall + BASE,
        prior=BASE,
        extra_cpu=time.process_time() - proc - cpu,
        options=opts,
    )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    path = D / (sys.argv[1] + ".json.gz")
    assert not path.exists()
    obj = run()
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(
                    obj, allow_nan=False, default=lambda x: x.item(), separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )
