"""Independent grading and archive checks for the unchanged controller runs."""

import csv
import sys

import numpy as np

from ..adaptive_bond_scaling.design import design, hash_obj, path, read, save, sha
from ..adaptive_bond_scaling.diagnose import even
from ..multilayer_scaling.driven import matrix
from ..multilayer_scaling.grade import assess
from ..multilayer_scaling.worker import digest, load
from .observe import loss, metrics
from .old_run import ARCHIVE, DATA, JOBS, LIMIT, TEMP


def folder(key):
    return DATA if key in JOBS else DATA.parent / "strongold"


def depth(key):
    return JOBS.get(key, 75)


def inputs(key):
    case, k = key.split("-")
    strong = key not in JOBS
    tag = f"{case}-{20 if strong else depth(key)}-{k}-1.json.gz"
    run = folder(key) / (key + ".json.gz")
    r = read(run)
    hist = read(ARCHIVE / "runs" / tag)
    graded = read(ARCHIVE / "scores" / tag)
    assert graded["run"] == sha(ARCHIVE / "runs" / tag)
    refs = DATA.parent / "refs" / (case + ".json.gz")
    ref = read(refs)
    ev = design(case, depth(key))[-1]
    expansion = design(case, ref["D"])[-1]
    assert hash_obj(ev) == r["schedule"] and hash_obj(expansion) == ref["schedule"]
    assert ev == expansion[: len(ev)] and len(expansion) == len(ref["rows"])
    for f in ("kick", "input", "entered", "source", "opts", "plan"):
        assert r[f] == hist[f], (key, f)
    assert (
        r["limit"] == LIMIT and r["kick"] == 0.001 and r["M"] == sum(e["op"] == "bath" for e in ev)
    )
    if strong:
        spec = read(folder(key) / "plan.json")
        assert spec["schedules"][key] == r["schedule"] and spec["baseline"] == r["plan"]
    else:
        assert r["schedule"] == hist["schedule"] and r["M"] == hist["M"]
    if key == "11dweak-short":
        # The first archived attempt lacks the last three outputs.
        hist = read(ARCHIVE / "runs" / tag.replace("-1.json", "-4.json"))
        assert hist["stop"] == "complete"
    arrays = [r["input"], r["entered"]] + [x["output"] for x in r["calls"] if "output" in x]
    old = [hist["input"], hist["entered"]] + [x["output"] for x in hist["calls"] if "output" in x]
    same = sum(a == b for a, b in zip(arrays, old))
    if not strong:
        assert same == min(len(arrays), len(old)), key
    for x, e, h in zip(r["calls"], ev, arrays[1:]):
        assert x["input"] == h and all(x[f] == v for f, v in e.items() if f != "U")
    return (
        r,
        ref,
        graded["states"] if not strong else [],
        arrays,
        dict(run=sha(run), ref=sha(refs), same_events=same - 2),
    )


def score(key, *, strong=None):
    if strong is not None:
        assert strong == (key not in JOBS)
    r, ref, arch, arrays, meta = inputs(key)
    case = key.split("-")[0]
    samples = []
    for i, h in enumerate(arrays, -1):
        y = load(path(case) if i < 0 else TEMP / key / f"{i}.npz")
        assert digest(y) == h
        a = matrix(y)
        extra = metrics(case, max(i, 0), a)
        extra.update(
            norm=float(np.linalg.norm(a)), hermiticity=float(np.linalg.norm(a - a.conj().T))
        )
        if i > 0:
            b = ref["rows"][i - 1]
            x = r["calls"][i - 1]
            extra.update(omitted=b["omitted"], L4=b["L4"], L6=b["L6"])
            if x["op"] == "bath" and "left" in x["info"]:
                L, dL = loss(case, i, x["info"]["left"], x["info"]["width"])
                extra.update(L_support=L, radius_support=dL)
        # Include leakage anywhere outside the independent physical sector.
        z = even(case, max(0, i))
        q = np.arange(len(z))
        idx = np.sort(q ^ (q << 1))
        a[np.ix_(idx, idx)] -= z
        raw = float(np.linalg.norm(a))
        samples.append(dict(event=i, digest=h, **assess(raw, ref["radius"]), **extra))
    save(folder(key) / (key + ".scores.json.gz"), dict(**meta, states=samples))
    print(key, r["stop"], len(samples) - 2, max(x["upper"] for x in samples), flush=True)


def check_observables(key, calls, states):
    """Recheck all saved spin distances and actual bath partitions without scratch arrays."""
    case = key.split("-")[0]
    rows = read(DATA.parent / "observe" / (case + ".json.gz"))["rows"]
    for s in states:
        i = s["event"]
        b = rows[max(i, 0)]
        z = np.asarray(s["z"])
        assert len(z) == len(b["z"])
        assert abs(np.linalg.norm(z - b["z"]) - s["z_error"]) < 1.0e-12
        assert abs(np.linalg.norm(z - b["z_omitted"]) - s["z_omitted_error"]) < 1.0e-12
        assert s["z_signal"] == b["z_signal"]
        if i > 0:
            x = calls[i - 1]
            if x["op"] == "bath" and "left" in x["info"]:
                q = x["info"]
                assert (s["L_support"], s["radius_support"]) == loss(case, i, q["left"], q["width"])


def summary(key):
    r, ref, arch, arrays, meta = inputs(key)
    g = read(folder(key) / (key + ".scores.json.gz"))
    assert all(g[f] == value for f, value in meta.items())
    ss = g["states"]
    assert [x["digest"] for x in ss] == arrays
    check_observables(key, r["calls"], ss)
    for i, x in enumerate(ss, -1):
        assert i == x["event"] and all(
            x[f] == v for f, v in assess(x["raw"], ref["radius"]).items()
        )
        if i > 0:
            b = ref["rows"][i - 1]
            assert all(x[f] == b[f] for f in ("omitted", "L4", "L6"))
    gap = max(abs(x["raw"] - y["raw"]) for x, y in zip(ss, arch)) if arch else None
    assert gap is None or gap < 1.0e-10
    first = next((x["event"] for x in ss if x["point"] != "pass"), None)
    peak = max(ss, key=lambda x: x["upper"])
    last = ss[-1]
    through = len(ss) - 2
    calls = r["calls"]
    all_cost = [r["setup"], *calls]
    assert all(abs(r[f] - sum(x[f] for x in all_cost)) < 1.0e-7 for f in ("cpu", "wall"))
    ok = (
        r["stop"] == "complete"
        and len(ref["rows"]) >= through == len(design(key.split("-")[0], depth(key))[-1])
        and first is None
    )

    # First onset of a sustained error for at least eight consecutive accepted outputs.
    def onset(t):
        return next(
            (i - 1 for i in range(2, len(ss) - 7) if all(x["raw"] > t for x in ss[i : i + 8])), None
        )

    return dict(
        key=key,
        D=depth(key),
        baths=r["M"],
        wall_limit=r["limit"],
        calls=len(calls),
        through=through,
        stop=r["stop"],
        passed=ok,
        first_nonpass=first,
        first_miss=next((x["event"] for x in ss if x["point"] == "miss"), None),
        prefix=first - 1 if first is not None else through,
        peak_event=peak["event"],
        peak_upper=peak["upper"],
        last_upper=last["upper"],
        last_omission=last["omitted"],
        last_raw_over_omission=last["raw"] / last["omitted"],
        last_z_error=last["z_error"],
        last_z_omitted_error=last["z_omitted_error"],
        last_z_signal=last["z_signal"],
        cpu=r["cpu"],
        wall=r["wall"],
        rss=max(x["rss"] for x in all_cost),
        max_bond=max(max(x["bonds"]) for x in calls if "output" in x),
        max_hermiticity=max(x["hermiticity"] for x in ss),
        max_norm_drift=max(abs(x["norm"] - 1.0) for x in ss),
        archived_hashes_equal=meta["same_events"],
        max_common_grade_gap=gap,
        onset_1e_5=onset(1e-5),
        onset_1e_4=onset(1e-4),
        onset_1e_3=onset(1e-3),
        onset_5e_3=onset(5e-3),
    )


def pilot():
    key = "9duniform-published"
    r = read(DATA / (key + ".json.gz"))
    out = []
    events = len(design(key.split("-")[0], depth(key))[-1])
    for i in (10, 26, 55):
        if len(r["calls"]) < i:
            continue
        elapsed = sum(x["wall"] for x in r["calls"][:i])
        out.append(
            dict(event=i, elapsed=elapsed, linear_wall=r["setup"]["wall"] + elapsed * events / i)
        )
    return out


def report(check=False, jobs=JOBS):
    result = [summary(k) for k in jobs]
    path = folder(result[0]["key"]) / "summary.csv"
    p = DATA / "pilot.json"
    if check:
        with path.open() as f:
            assert list(csv.DictReader(f)) == [
                {k: "" if v is None else str(v) for k, v in row.items()} for row in result
            ]
        if jobs == JOBS:
            assert read(p) == pilot()
        print("Baseline schedule, hash, cost and grading checks passed")
    else:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(result)
        if jobs == JOBS:
            save(p, pilot())


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        report(True)
    elif sys.argv[1:] == ["tables"]:
        report()
    else:
        for k in sys.argv[1:] or JOBS:
            score(k)
        if not sys.argv[1:]:
            report()
