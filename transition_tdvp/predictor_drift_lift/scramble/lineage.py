"""Compare independently regenerated setup and target tensor digests across releases.

No solver calls. Each candidate re-export is checked against a common dense
reference. The process argument padding is varied to exercise TT-SVD rounding.
"""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess, sys, threading
from . import gauges
from .baseline import HERE, old


def probe():
    threading.Thread(target=old.watchdog, daemon=True).start()
    keys = sys.argv[1].strip().split(",")
    if keys == ["probe"]:
        rows = [next(gauges.sample([idx])) for idx in (40, 52)]
    else:
        rows = list(gauges.sample(set(map(int, keys))))
    print(json.dumps(dict(rows=rows, rss=old.rss()), default=lambda x: x.item(), allow_nan=False))


def run(args):
    n, indices = args
    code = "probe" if indices is None else ",".join(map(str, indices))
    cmd = [sys.executable, "-Bu", "-m", __spec__.name, code.ljust(90 + n)]
    r = json.loads(subprocess.check_output(cmd))
    return dict(padding=n, indices=indices, **r)


def merge(history, goals):
    left = {
        (key, role, h)
        for key, x, y in goals
        for role, h in (("setup_digest", x), ("target_digest", y))
    }
    dense = {}
    peak = 0
    for run in history:
        assert 0 < run["rss"] < 2048
        for row in run["rows"]:
            key = tuple(row["key"])
            assert dense.setdefault(key, row["dense"]) == row["dense"]
            peak = max(peak, max(q["error"] + q["tail"] for q in row["checks"].values()))
            assert peak < 1e-10
            for k in ("setup_digest", "target_digest"):
                left.discard((key, k, row[k]))
    return left, peak


def verify(folder=HERE):
    gauges.validate(folder)
    data = json.loads((folder / "lineage.json").read_text())
    assert data["source"] == sha256(Path(__file__).read_bytes()).hexdigest()
    oldruns = json.loads((folder / "gauges.json").read_text())["runs"]
    goals = gauges.wanted(folder)
    left, peak = merge(oldruns + data["runs"], goals)
    number = len({(k, "input", x) for k, x, y in goals}) + len(
        {(k, "target", y) for k, x, y in goals}
    )
    return dict(desired=number, unresolved=len(left), peak=peak)


def reconstruct():
    runs = []
    goals = gauges.wanted(HERE)
    before = json.loads((HERE / "gauges.json").read_text())["runs"]
    with ThreadPoolExecutor(2) as workers:
        jobs = [(0, [i for i, job in gauges.relevant() if job[1] != "far9"])]
        jobs.extend(
            (n, [i for i, job in gauges.relevant() if job[1] == "far9"]) for n in (160, 192)
        )
        runs.extend(workers.map(run, jobs))
        unresolved, _ = merge(before + runs, goals)
        if unresolved:
            extra = list(workers.map(run, ((n, None) for n in range(0, 256, 16))))
            runs += extra
            for item in extra:
                useful = {
                    row["key"][1]
                    for row in item["rows"]
                    if any(
                        (tuple(row["key"]), name, row[name]) in unresolved
                        for name in ("setup_digest", "target_digest")
                    )
                }
                needed = {
                    k[:-1]
                    for k, _, _ in unresolved
                    if ("far9" in useful and k[1] == "far9")
                    or ("interacting" in useful and k[1] != "far9")
                }
                if needed:
                    runs.append(
                        run((item["padding"], [i for i, job in gauges.relevant() if job in needed]))
                    )
                    unresolved, _ = merge(before + runs, goals)
    payload = dict(source=sha256(Path(__file__).read_bytes()).hexdigest(), runs=runs)
    (HERE / "lineage.json").write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(verify())


if __name__ == "__main__":
    if len(sys.argv) > 1:
        probe()
    else:
        reconstruct()
