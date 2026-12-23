"""Grade streaming fallback snapshots, or match every repetition output by digest."""

import csv
import sys

import numpy as np

from ..adaptive_bond_scaling.clusters import measure
from ..adaptive_bond_scaling.design import design, hash_obj, read, roots, save, sha
from ..adaptive_bond_scaling.score import dense
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import digest, load
from .observe import loss, metrics
from .old_run import ARCHIVE, DATA, TEMP
from .old_score import check_observables
from .old_stream import FOLDER, PLAN, label, order, prepared


def inputs(key, rep):
    frozen = read(PLAN)
    task = frozen["tasks"][key]
    case = task["case"]
    tag = label(key, rep)
    src = FOLDER / (tag + ".json.gz")
    r = read(src)
    events = design(case, 5)[-1]
    g = FOLDER / (tag + ".scores.json.gz")
    p = DATA.parent / "refs" / (case + ".json.gz")
    info = read(p)
    assert r["schedule"] == hash_obj(events) == task["schedule"] == info["schedule"]
    assert (
        r["plan"] == sha(PLAN)
        and r["input"] == task["digest"]
        and r["source"] == task["source"] == sha(prepared(case))
    )
    assert (
        r["kick"] == frozen["kick"]
        and r["opts"] == task["opts"]
        and r["limit"] == task["limit"]
        and r["M"] == task["M"]
    )
    assert len(r["calls"]) <= len(events)
    digests = [r["input"], r["entered"]]
    for x, e in zip(r["calls"], events):
        assert x["input"] == digests[-1] and all(x[k] == v for k, v in e.items() if k != "U")
        if "output" in x:
            digests.append(x["output"])
        else:
            assert x == r["calls"][-1]
    if r["stop"] == "complete":
        assert len(digests) == len(events) + 2
    for f in ("cpu", "wall"):
        assert abs(r[f] - r["setup"][f] - sum(x[f] for x in r["calls"])) < 1e-6
    hist = ARCHIVE / "runs" / f"{case}-5-{task['key']}-1.json.gz"
    old = None
    if hist.exists():
        h = read(hist)
        prior = [h["input"], h["entered"]] + [x["output"] for x in h["calls"] if "output" in x]
        old = sum(a == b for a, b in zip(digests, prior)) - 2
    return case, r, info, digests, g, dict(run=sha(src), ref=sha(p), archived_same_events=old)


def score(key, rep=1):
    case, r, info, digests, g, meta = inputs(key, rep)
    if g.exists():
        return
    other = read(FOLDER / (key + ".scores.json.gz")) if rep > 1 else None
    if other and other["ref"] == meta["ref"] and [s["digest"] for s in other["states"]] == digests:
        # Grade by identity only when every output has the same hash and the same references.
        states = other["states"]
        meta.update(identical_to=other["run"])
    else:
        states = []
        for i, h in enumerate(digests, -1):
            j = max(i, 0)
            if j > len(info["rows"]):
                break
            y = load(prepared(case) if i < 0 else TEMP / "stream" / label(key, rep) / f"{i}.npz")
            assert digest(y) == h
            if info["observer"] == "clusters":
                raw, radius = measure(case, j, y, info)
            else:
                raw = dense(y, np.load(roots(case) / f"{j}.npy", mmap_mode="r"))
                radius = info["radius"]
            extra = metrics(case, j, y)
            if i > 0:
                t = info["rows"][i - 1]
                extra.update(omitted=t["omitted"], L4=t["L4"], L6=t["L6"])
                x = r["calls"][i - 1]
                if x["op"] == "bath" and "left" in x["info"]:
                    L, dL = loss(case, i, x["info"]["left"], x["info"]["width"])
                    extra.update(L_support=L, radius_support=dL)
            states.append(dict(event=i, digest=h, **assess(raw, radius), **extra))
    save(g, dict(**meta, states=states))
    print(
        label(key, rep),
        r["stop"],
        len(states) - 2,
        max(x["upper"] for x in states),
        next((x["event"] for x in states if x["point"] != "pass"), "-"),
        flush=True,
    )


def summary(key, rep):
    case, r, info, digests, g, meta = inputs(key, rep)
    q = read(g)
    assert all(q[k] == v for k, v in meta.items())
    states = q["states"]
    check_observables(key, r["calls"], states)
    assert [x["digest"] for x in states] == digests[: len(states)]
    assert len(states) == min(len(digests), len(info["rows"]) + 2)
    if "identical_to" in q:
        assert rep > 1
        other = read(FOLDER / (key + ".scores.json.gz"))
        assert other["run"] == q["identical_to"] and other["states"] == states
    for i, x in enumerate(states, -1):
        assert x["event"] == i and all(
            x[k] == v for k, v in assess(x["raw"], info["radius"]).items()
        )
        if i > 0:
            b = info["rows"][i - 1]
            assert all(x[k] == b[k] for k in ("omitted", "L4", "L6"))
    first = next((x["event"] for x in states if x["point"] != "pass"), None)
    miss = next((x["event"] for x in states if x["point"] == "miss"), None)
    peak = max(states, key=lambda x: x["upper"])
    end = states[-1]
    omitted = end.get("omitted", 0.0)
    calls = r["calls"]
    return dict(
        key=key,
        rep=rep,
        D=5,
        baths=r["M"],
        wall_limit=r["limit"],
        calls=len(calls),
        through=len(digests) - 2,
        graded=len(states) - 2,
        stop=r["stop"],
        missing_reference=len(digests) - len(states),
        passed=(r["stop"] == "complete" and first is None and len(digests) == len(states)),
        first_nonpass=first,
        first_miss=miss,
        prefix=first - 1 if first is not None else len(states) - 2,
        peak_event=peak["event"],
        peak_upper=peak["upper"],
        last_upper=end["upper"],
        last_omission=omitted,
        last_raw_over_omission=end["raw"] / omitted if omitted > 1e-6 else None,
        last_z_error=end["z_error"],
        last_z_omitted_error=end["z_omitted_error"],
        last_z_signal=end["z_signal"],
        cpu=r["cpu"],
        wall=r["wall"],
        rss=max(x["rss"] for x in [r["setup"], *calls]),
        max_bond=max([max(r["converted"])] + [max(x["bonds"]) for x in calls if "output" in x]),
        archived_hashes_equal=meta["archived_same_events"],
    )


def report(check=False):
    rows = []
    for key, _ in order([]):
        rep = 1
        while rep == 1 or (FOLDER / (label(key, rep) + ".json.gz")).exists():
            rows.append(summary(key, rep))
            rep += 1
    path = FOLDER / "summary.csv"
    if check:
        with path.open() as f:
            assert list(csv.DictReader(f)) == [
                {k: "" if v is None else str(v) for k, v in row.items()} for row in rows
            ]
        print("Streaming schedules, trajectories, costs and grades checked", len(rows))
    else:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        report(True)
    elif sys.argv[1:] == ["tables"]:
        report()
    elif sys.argv[1:] == ["ready"]:
        for k, _ in order([]):
            for rep in (1, 2, 3):
                if (FOLDER / (label(k, rep) + ".json.gz")).exists():
                    score(k, rep)
    else:
        for item in order(sys.argv[1:]):
            score(*item)
        if not sys.argv[1:]:
            report()
