"""Post-process immutable outputs only. The measured loss never controls an update."""

import sys, time
import numpy as np
from .design import JOBS, ARMS, raw, snapshot, read, save, inputs, schedule, scored
from ..multilayer_scaling.prepare import observer
from ..multilayer_scaling.worker import load, digest, initialize
from ..multilayer_scaling.grade import assess
from ..adaptive_local_lift.solver import start
from .external import Mixed


def diagnostics(y):
    norm, adjoint = np.ones((1, 1)), np.ones((1, 1))
    for x in y:
        b = x.reshape(len(x), -1)
        z = x.reshape(-1, x.shape[-1])
        norm = z.conj().T @ (norm @ b).reshape(z.shape)
        adjoint = x[:, [0, 2, 1, 3], :].reshape(z.shape).T @ (adjoint @ b).reshape(z.shape)
    return dict(
        norm=float(np.sqrt(norm.item().real)),
        skew=float(np.sqrt(max(0.0, 2 * (norm.item() - adjoint.item()).real))),
    )


def ready(k, arms):
    return all(f.exists() and read(f)["stop"] != "interrupted" for f in (raw(k, m) for m in arms))


def grade(k, j, arms=ARMS):
    ts = time.perf_counter()
    obs = Mixed() if j["kind"] == "mixed" else observer(dict(j, drive=j["kind"] == "driven"))
    y = load(inputs(j))
    common = assess(*obs.score(y))
    assert common["point"] == "pass"
    logs = {m: read(raw(k, m)) for m in arms}
    assert all(t["input"] == digest(y) for t in logs.values())
    rows = []
    counts = np.zeros(j["m"])
    T = np.tile(np.eye(2), (j["m"], 1, 1))
    failures = {}
    agenda = [dict(layer=0, index=0, k=0, j=-1, op="input", q=0.0), *schedule(j)]
    for i, e in enumerate(agenda):
        if time.perf_counter() - ts > 800:
            break
        q, h = e["q"], e["j"]
        row = dict(event=i, **e)
        if h >= 0:
            row.update(obs.step(h, q))
            if j["kind"] not in ("mixed", "driven"):
                r = h // 2
                T[r] = np.array([[1 - q, q], [q, 1 - q]]) @ T[r]
                counts[r] = 0.5 * (1 - (1 - 2 * q) * (1 - 2 * counts[r]))
                assert abs(T[r, 1, 0] - counts[r]) < 2e-14
                if e["index"] == j["m"] and j["kind"] != "shuffle":
                    assert np.max(abs(counts - 0.5 * (1 - (1 - 2 * q) ** e["layer"]))) < 2e-14
                    row["effective"] = float(counts[0])
                    if j["target"] and i == len(agenda) - 1:
                        assert abs(counts[0] - j["target"]) < 2e-14
                if q == 0.5 and e["layer"] > 1:
                    assert row["change"] == 0
        elif i:
            row.update(obs.rotate())
            assert abs(row["L4"]) < row["e4"] and row["change"] > 0
        for m, log in logs.items():
            if i and (len(log["calls"]) < i or "output" not in log["calls"][i - 1]):
                continue
            cores = load(snapshot(k, m, i))
            if i:
                a = log["calls"][i - 1]
                assert a["output"] == digest(cores) and all(a[name] == v for name, v in e.items())
            else:
                assert log["entered"] == digest(cores)
            grade = assess(*obs.score(cores))
            if i:
                grade.update(diagnostics(cores))
            if h >= 0 and log["method"] in ("lift", "local"):
                w, l = a["info"]["width"], a["info"]["left"]
                assert l == start(j["n"], h, 2 if j["kind"] == "mixed" else 3, w)
                grade.update(width=w, left=l, actual=row[f"L{w}"], eactual=row[f"e{w}"])
            if grade["point"] != "pass":
                failures.setdefault(m, e["k"])
            row[m] = grade
        rows.append(row)
    save(
        scored(k),
        dict(
            input=common,
            rows=rows,
            stop="complete" if len(rows) == len(agenda) else "observer-wall",
            observer=type(obs).__module__,
            seconds=time.perf_counter() - ts,
        ),
    )
    print(
        k,
        failures,
        "peak %",
        *[round(max(r[m]["raw"] for r in rows if m in r) * 100, 4) for m in arms],
        flush=True,
    )


if __name__ == "__main__":
    initialize()
    if sys.argv[1:2] == ["watch"]:
        lane, lanes = map(int, sys.argv[2:])
        while True:
            pending = [
                k for i, k in enumerate(JOBS) if i % lanes == lane and not scored(k).exists()
            ]
            if not pending:
                break
            for k in pending:
                if ready(k, ARMS):
                    grade(k, JOBS[k])
            time.sleep(3)
    else:
        for k in sys.argv[1:] or JOBS:
            if not scored(k).exists() and ready(k, ARMS):
                grade(k, JOBS[k])
