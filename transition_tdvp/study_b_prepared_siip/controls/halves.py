"""Use supplied post-bath half-chain MPOs from the independent larger observer."""

import hashlib
import subprocess
import sys
from time import perf_counter as now
from time import process_time

import numpy as np

from ...adaptive_local_lift.solver import physical
from ...compact_siip.adaptive import tt
from .. import large
from ..large import certificate, guess
from ..large.geometry import change
from . import audit, run
from . import bank as b

MATRIX = audit.load(b.HERE / "halves.json")
DIR = b.HERE / "longer"


EXTRA = audit.load(b.HERE / "seventeen.json")
SIZES = MATRIX["half"] + [EXTRA["half"]]


def source(h):
    return guess if h == EXTRA["half"] else large


def read(h):
    y, r = source(h).sample(h, MATRIX["v"], large.TC, h // 2)
    if h == EXTRA["half"]:
        assert r is None
        r = certificate.radius(h // 2)
    for a in y:
        a.flags.writeable = False
    return y, r


def prep(h, path):
    start, proc = now(), process_time()
    y, r = read(h)
    raw = source(h).record(h, MATRIX["v"], large.TC)
    assert raw["p"] == 0.5 and raw["states"][-1]["done"] == h // 2
    a = tt([c.copy() for c in y])
    a.move_center(0)
    a.move_center(h - 1)
    geom = []
    # Both edge marginals are reductions of the supplied physical amplitude.
    for w in [4, 6, 8]:
        k = w // 2
        a.move_center(h - 1)
        left = physical(a, h - k, k)
        a.move_center(0)
        right = physical(a, 0, k)
        both = np.kron(left, right)
        assert abs(np.trace(both) - 1) < 1e-10
        after = b.bridge.channel(both, k)
        local = b.ref.entropy(after) - b.ref.entropy(both)
        geom.append(
            dict(
                w=w, left=h - k, loss=b.bridge.ENT - local, uncertainty=2 * change(2 * r + 1e-10, w)
            )
        )
    opposite = []
    for j in (0, h - 1):
        image = list(y)
        image[j] = y[j][:, ::-1, :]
        opposite.append(abs(b.chain_overlap(y, image)))
    assert max(opposite) < 2 * r + 1e-9
    target = run._target(y, b.EXPOSURE)
    effect = [t.copy() for t in target]
    effect[h - 1][:, :, :1] -= y[-1]
    derivative = [t.copy() for t in target]
    p = b.PROB
    derivative[h - 1][:, :, :1] *= -(1 - 2 * p) / (2 * (1 - p))
    derivative[h - 1][:, :, 1:] *= (1 - 2 * p) / (2 * p)
    ranks = {
        label: int(b.joins.complexity(mpo)[0])
        for label, mpo in [
            ("input", y),
            ("target", target),
            ("update", effect),
            ("velocity", derivative),
        ]
    }
    meta = dict(
        key=f"join{h}",
        n=2 * h,
        half=h,
        digest=b.digest(y),
        bonds=[x.shape[-1] for x in y[:-1]],
        rank=run.profile(y),
        guard=2 * b.GUARD,
        exposure=b.EXPOSURE,
        probability=b.PROB,
        input_radius=r,
        opposite=opposite,
        geom=geom,
        ranks=ranks,
        observer=now() - start,
        observer_cpu=process_time() - proc,
        rss=b.rss(),
        bank=large.name(h, MATRIX["v"], large.TC),
        source_hash=raw["states"][-1]["hash"],
    )
    assert all(t["loss"] - t["uncertainty"] > 0.1 for t in geom)
    b.write(path, meta)
    print(meta["key"], r, ranks, geom, flush=True)


def job(h, arm, path):
    b.initialize()
    if arm == "prep":
        prep(h, path)
        return
    start, proc = now(), process_time()
    y, r = read(h)
    meta = audit.load(DIR / f"join{h}_prep.json")
    assert b.digest(y) == meta["digest"] and meta["input_radius"] == r
    row = dict(
        key=meta["key"],
        digest=meta["digest"],
        load=now() - start,
        load_cpu=process_time() - proc,
        load_rss=b.rss(),
    )
    if arm.startswith("new"):
        row["solver_sha"] = hashlib.sha256(run.SOLVER.read_bytes()).hexdigest()
    states, data = run.timed(y, 2 * h, h - 1, arm)
    row.update(data)
    start, proc = now(), process_time()
    assert b.digest(y) == row["digest"]
    trace = []
    for u, z in states:
        p = -0.5 * np.expm1(-2 * u)
        radius = (2 + r) * r * (np.sqrt(1 - p) + np.sqrt(p))
        error = run.chain_distance(z, run._target(y, u))
        trace.append(
            dict(
                u=u,
                p=p,
                radius=radius,
                error=error,
                upper=error + radius + meta["guard"],
                rank=run.profile(z),
                drift=abs(np.sqrt(b.chain_overlap(z, z).real) - 1),
                skew=run.chain_distance(z, [a[:, [0, 2, 1, 3], :].conj() for a in z]),
            )
        )
    peak = max(q["upper"] for q in trace)
    first = next((q["u"] for q in trace if q["upper"] >= 0.01), None)
    row.update(
        trace=trace,
        peak=peak,
        first_fail=first,
        total_rss=b.rss(),
        observer=now() - start,
        observer_cpu=process_time() - proc,
    )
    row["passed"] = bool(
        peak < 0.01
        and states[-1][0] == b.EXPOSURE
        and row["status"] == "complete"
        and row["seconds"] < run.BUDGET
        and row["observer"] < run.OBSERVER
    )
    b.write(path, row)
    print(
        path.stem,
        row["backend"],
        row["status"],
        row["seconds"],
        row["peak"],
        row["rss"],
        row["passed"],
        flush=True,
    )


def check():
    code, path = (b.HERE / "halves.sha256").read_text().split()
    assert code == hashlib.sha256(b.Path(path).read_bytes()).hexdigest()
    code, path = (b.HERE / "seventeen.sha256").read_text().split()
    assert code == hashlib.sha256(b.Path(path).read_bytes()).hexdigest()
    rows = []
    for h in SIZES:
        meta = audit.load(DIR / f"join{h}_prep.json")
        r = source(h).record(h, MATRIX["v"], large.TC)
        s = r["states"][-1]
        assert meta["observer"] < run.OBSERVER and meta["rss"] < 2048
        assert meta["exposure"] == b.EXPOSURE and meta["probability"] == b.PROB
        for g in meta["geom"]:
            assert (
                abs(g["uncertainty"] - 2 * change(2 * meta["input_radius"] + 1e-10, g["w"])) < 1e-12
            )
        assert (
            meta["source_hash"] == s["hash"]
            and s["done"] == h // 2
            and (certificate.radius(h // 2) if h == EXTRA["half"] else s["radius"])
            == meta["input_radius"]
        )
        assert meta["bonds"] == s["bonds"] and meta["guard"] == 2 * b.GUARD
        assert all(g["loss"] - g["uncertainty"] > 0.1 for g in meta["geom"])
        for arm in ("stock", "new-off", "relaxed-off"):
            path = DIR / f"join{h}_{arm}.json"
            if arm == "relaxed-off" and not path.exists():
                continue
            row = audit.load(path)
            assert row["arm"] == arm
            audit.validate(row, meta)
            if row["status"] != "memory":
                for q in row["trace"]:
                    p = q["p"]
                    r = meta["input_radius"]
                    assert abs(q["radius"] - (2 + r) * r * (np.sqrt(1 - p) + np.sqrt(p))) < 1e-14
            rows.append((h, arm, row["passed"]))
    return rows


def schedule(args):
    DIR.mkdir(exist_ok=True)
    for arm in ("prep", "stock", "new-off", "relaxed-off"):
        for h in SIZES:
            if h == EXTRA["half"] and arm not in ["prep"] + EXTRA["arms"]:
                continue
            label = f"join{h}_{arm}"
            if args and arm not in args and label not in args:
                continue
            p = DIR / (label + ".json")
            if p.exists():
                continue
            start = now()
            r = subprocess.run(
                [sys.executable, "-Bu", "-m", __spec__.name, "worker", str(h), arm, str(p)]
            )
            if r.returncode == 77:
                b.write(
                    p,
                    dict(
                        key=f"join{h}",
                        arm=arm,
                        status="memory",
                        passed=False,
                        wall_process=now() - start,
                    ),
                )
            else:
                r.check_returncode()


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        job(int(sys.argv[2]), sys.argv[3], b.Path(sys.argv[4]))
    elif sys.argv[1:2] == ["check"]:
        print(check())
    else:
        schedule(sys.argv[1:])
