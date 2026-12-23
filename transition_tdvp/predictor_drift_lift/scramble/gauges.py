"""Independent export checks for nine-site and spectator TT gauges. No solver is run."""

import json, sys, subprocess, threading
from hashlib import sha256
from pathlib import Path
from . import baseline as b
from .baseline import HERE, old, obs
from .observer import check_conversion
from .audit import archived, key


def relevant():
    for i, q in enumerate(b.inventory(False)):
        if q[1] in ("interacting", "matched", "far9"):
            yield i, q


def sample(indices):
    for i, job in relevant():
        if i not in indices:
            continue
        for f, d, ops, prep, err in b.frames(*job):
            o = obs.Observe(f, {})
            checks = check_conversion(f, o)
            h = sha256()
            for x in (f.x[0], f.z):
                h.update(x.tobytes())
            if hasattr(f, "q"):
                h.update(f.q.tobytes())
            yield dict(
                i=i,
                key=job + (d,),
                dense=h.hexdigest(),
                setup_digest=old.digest(f.raw),
                target_digest=old.digest(o.goal),
                checks=checks,
                err=err,
            )


def wanted(folder):
    previous = archived()
    result = set()
    for item in old.read(folder / "baseline-replay.jsonl.gz"):
        if item["case"] not in ("matched", "interacting", "far9"):
            continue
        for row in (item, previous[key(item)]):
            result.add((key(item), row["setup_digest"], row["target_digest"]))
    return result


def validate(folder=HERE):
    payload = json.loads((folder / "gauges.json").read_text())
    assert payload["source"] == sha256(Path(__file__).read_bytes()).hexdigest()
    goals = wanted(folder)
    left = goals.copy()
    dense = {}
    peak = 0.0
    for run in payload["runs"]:
        assert 0 < run["rss"] < 2048
        for r in run["rows"]:
            k = tuple(r["key"])
            assert dense.setdefault(k, r["dense"]) == r["dense"]
            peak = max(peak, max(z["error"] + z["tail"] for z in r["checks"].values()))
            left.discard((k, r["setup_digest"], r["target_digest"]))
    assert len(dense) == 132 and peak < 1e-10
    return dict(
        desired=len(goals),
        unresolved=len(left),
        peak=peak,
        cases=len(dense),
        launches=len(payload["runs"]),
    )


def main():
    if len(sys.argv) > 1:
        threading.Thread(target=old.watchdog, daemon=True).start()
        rows = list(sample(set(map(int, sys.argv[1].split(",")))))
        print(
            json.dumps(dict(rows=rows, rss=old.rss()), default=lambda x: x.item(), allow_nan=False)
        )
        return
    left = wanted(HERE)
    runs = []
    for attempt in range(5):
        needed = {k[:-1] for k, _, _ in left}
        ids = [i for i, q in relevant() if q in needed]
        if not ids:
            break
        arg = ",".join(map(str, ids))
        cmd = [sys.executable, "-Bu", "-m", __spec__.name, arg] + ["pad"] * attempt
        r = json.loads(subprocess.check_output(cmd))
        runs.append(dict(attempt=attempt, **r))
        for row in r["rows"]:
            left.discard((tuple(row["key"]), row["setup_digest"], row["target_digest"]))
        print(attempt, len(ids), len(left), flush=True)
    payload = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(), runs=runs)
    (HERE / "gauges.json").write_text(
        json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(validate())


if __name__ == "__main__":
    main()
