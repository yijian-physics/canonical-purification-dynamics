"""Independent observers. Match accepted outputs by hash, then score both arms."""

import sys, time
import numpy as np
from .config import OUT, JOBS, METHODS, events, rawlog, snap, save, read, effective
from .prepare import observer
from .worker import load, digest
from ..interacting_scaling.probes.observe import initialize
from ..dynamical_markov.spatial_reference import chain_distance
from ..study_b_prepared_siip.large.geometry import start

GUARD = 2e-6


def assess(raw, radius):
    hi = raw + radius + GUARD
    lo = max(0.0, raw - radius - GUARD)
    return dict(
        raw=raw,
        radius=radius,
        upper=hi,
        lower=lo,
        point="pass" if hi < 0.01 else "miss" if lo >= 0.01 else "uncertain",
    )


def path(key):
    return OUT / "scores" / (key + ".gz")


def ready(key, job):
    return all(
        p.exists() and read(p)["stop"] != "interrupted"
        for p in (
            rawlog(key, m, r) for m in job.get("arms", METHODS) for r in range(1, job["reps"] + 1)
        )
    )


def grade(key, job):
    ts = time.perf_counter()
    obs = observer(job)
    arms = job.get("arms", METHODS)
    common = load(OUT / "inputs" / (job["source"] + ".npz"))
    init = assess(*obs.score(common))
    assert init["point"] == "pass"
    logs = {m: read(rawlog(key, m)) for m in arms}
    rows = []
    first = {}
    agenda = job.get("schedule", list(events(job)))
    counts = np.zeros(job["n"] // 2)
    for i, event in enumerate([dict(kind="input", k=0, layer=0, index=0, j=-1)] + agenda):
        row = dict(event=i, **event)
        j = event["j"]
        if i:
            if time.perf_counter() - ts > 600:
                break
            if j >= 0:
                row.update(obs.step(j, job["q"]))
                counts[j // 2] += job["q"] * (1 - 2 * counts[j // 2])
                if not job["drive"] and event["index"] == len(counts):
                    assert np.max(abs(counts - effective(job["q"], event["layer"]))) < 2e-14
                    row["effective"] = float(counts[0])
                    if job["target"] and i == len(agenda):
                        assert abs(counts[0] - job["target"]) < 2e-14
                if job["q"] == 0.5 and not job["drive"] and event["layer"] > 1:
                    assert row["change"] == 0
            else:
                row.update(obs.rotate())
        for m, d in logs.items():
            assert d["input"] == digest(common)
            if i and (i > len(d["calls"]) or "output" not in d["calls"][i - 1]):
                continue
            y = load(snap(key, m, i))
            if i:
                call = d["calls"][i - 1]
                assert all(call[k] == v for k, v in event.items()) and call["output"] == digest(y)
                if m == "lift" and j >= 0:
                    w = call["info"]["width"]
                    l = call["info"]["left"]
                    assert l == start(job["n"], j, 3, w)
                    row.update(width=w, left=l, actual=row[f"L{w}"], eactual=row[f"e{w}"])
            else:
                assert d["entered"] == digest(y)
                # Local.convert performs Hermitian projection. A truncated
                # common export need not be exactly Hermitian.
                delta = 0.0 if d["entered"] == d["input"] else float(chain_distance(y, common))
                row[m + "_conversion"] = delta
                if delta >= 1e-9:
                    skew = 0.5 * chain_distance(
                        common, [b[:, [0, 2, 1, 3], :].conj() for b in common]
                    )
                    assert m == "lift" and abs(skew - delta) < 1e-10
                assert delta < GUARD
            row[m] = assess(*obs.score(y))
            if row[m]["point"] != "pass":
                first.setdefault(m, i)
        rows.append(row)
    save(
        path(key),
        dict(
            observer=type(obs).__module__,
            seconds=time.perf_counter() - ts,
            input=init,
            rows=rows,
            stop="complete" if len(rows) == 1 + len(agenda) else "observer-wall",
        ),
    )
    print(
        key,
        first,
        [
            (r["k"], *(round(r[m]["raw"] * 100, 4) if m in r else None for m in arms))
            for r in rows
            if r["index"] == len(counts) and r["layer"] in (1, 2, 5, 10, 20)
        ],
        flush=True,
    )


def pending():
    lanes = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    lane = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    return [
        (k, j)
        for i, (k, j) in enumerate(JOBS.items())
        if i % lanes == lane and not path(k).exists()
    ]


if __name__ == "__main__":
    initialize()
    if sys.argv[1:2] == ["watch"]:
        while pending():
            for k, j in pending():
                if ready(k, j):
                    grade(k, j)
            time.sleep(3)
    else:
        for k in sys.argv[1:] or list(JOBS):
            if not path(k).exists() and ready(k, JOBS[k]):
                grade(k, JOBS[k])
