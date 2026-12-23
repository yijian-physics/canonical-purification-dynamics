"""Fresh held-out basis changes for the second freeze. Each call has a new process."""

import gzip, json, subprocess, sys, threading
from pathlib import Path
from unittest.mock import patch
from . import drift as d
from .feedback import Revised
from .isolated import campaign as iso
from .isolated.audit import grade, gate
import numpy as np

PATH = d.HERE / "rotation.jsonl.gz"


def jobs():
    seed = 947610
    for n in [5, 7]:
        for v in [23.0, 57.0, 91.0]:
            for t in [0.145, 1 / v]:
                for p in [0.0, 0.47, 0.5]:
                    for rep in range(2):
                        for arm in ["V2", "combined"][:: (-1 if (rep + seed) % 2 else 1)]:
                            yield (n, v, t, p, "held"), seed, rep, arm
                    seed += 1


def run(i):
    threading.Thread(target=d.m.watchdog, daemon=True).start()
    row, seed, rep, arm = list(jobs())[i]
    with patch.object(iso, "Context", Revised):
        result = iso.trial(row, seed, d.sha(d.HERE / "revision.sha256"), only=arm, rep=rep)
    result.update(launcher=d.sha(Path(__file__)), comparator=iso.identity())
    return result


def audit():
    cases = {}
    with gzip.open(PATH, "rt") as f:
        records = [json.loads(row) for row in f]
    assert len(records) == len(list(jobs())) == 144
    for r, (key, seed, rep, arm) in zip(records, jobs()):
        assert tuple(r["row"]) == key and r["seed"] == seed and r["rep"] == rep and r["rss"] < 2048
        assert r["launcher"] == d.sha(Path(__file__)) and r["comparator"] == iso.identity()
        assert r["source"] == d.sha(d.HERE / "revision.sha256")
        m = r["calls"][arm]
        gate(r, arm, m)
        assert r["margin"] == 2e-6 and m["bill"]["max_bond"] >= m["rank"]
        s, e = grade(m, 4, r["margin"])
        assert s in ("pass", "loss")
        tag = (r["digest"], s, e)
        if rep == 0:
            cases.setdefault(seed, dict(row=r))[arm] = tag
        else:
            prev = cases[seed][arm]
            assert prev[:2] == tag[:2] and abs(prev[-1] - e) < 1.0e-7
    selected = []
    wins = late = 0
    for case in cases.values():
        row = case["row"]
        n, v, t, p, _ = row["row"]
        a, b = case["V2"], case["combined"]
        assert a[0] == b[0]
        if (
            row["inputs"]["motion"] >= 0.02
            and row["inputs"]["overlap"] > 1e-4
            and row["windows"]["4"]["L"] <= 1.0e-4
        ):
            selected.append(b[2] / a[2])
            wins += int(b[1] == "pass") - int(a[1] == "pass")
            late += int(v * t >= 1 - 1e-12 and a[1] != "pass" and b[1] == "pass")
    result = dict(
        selected=len(selected),
        gains=wins,
        late=late,
        ratio=np.median(selected),
        **{k: sum(c[k][1] == "pass" for c in cases.values()) for k in ["V2", "combined"]},
    )
    result["met"] = bool(len(selected) >= 6 and wins >= 3 and late >= 1 and result["ratio"] < 0.75)
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(run(int(sys.argv[1])), default=lambda a: a.item(), allow_nan=False))
    else:
        rows = []
        for i, _ in enumerate(jobs()):
            rows.append(
                subprocess.check_output([sys.executable, "-B", "-m", __spec__.name, str(i)])
            )
        PATH.write_bytes(gzip.compress(b"".join(rows), mtime=0))
        print(audit())
