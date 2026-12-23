"""Compare a disposable, independently recomputed pair with the original ledger."""

from pathlib import Path
import json
import hashlib
import numpy as np
import sys
from .audit import load, HERE, verify17, ra


def arrays(where):
    s = load(where / "cert/main.json.gz")["seq"]
    t = load(where / "ranked/signed.json.gz")["logs"]
    assert len(s) == 7889 and len(t) == 3142
    return dict(
        lift=[[q["t"], q["i"], q["split"], q.get("continuous", -1)] for q in s],
        ranked=[[q["time"], q["idx"], q.get("upper", q["raw"]) + 2e-6] for q in t],
    )


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def compare(original):
    actual = arrays(HERE)
    expected = arrays(original)
    s = verify17()
    r = ra.grade(ra.HERE / "logs/tuned-s17v0.5.json.gz")
    data = {}
    for name, row in (("lift", s), ("ranked", r)):
        q = actual[name]
        distance = np.abs(np.asarray(q) - expected[name])
        assert row["status"] == "complete" and distance[:, :2].max() == 0
        assert distance.max() < 1e-8
        data[name] = {k: row[k] for k in ("peak", "common", "wall", "cpu", "rss", "observer")}
        data[name].update(count=len(q), difference=float(distance.max()), digest=digest(q))
    extra = json.loads((HERE / "ranked/density_log.json").read_text())
    data["density"] = {k: extra[k] for k in ("wall", "cpu", "rss")}
    return data


def archived():
    data = json.loads((HERE / "recheck.json").read_text())
    for key, q in arrays(HERE).items():
        row = data[key]
        assert row["count"] == len(q) and digest(q) == row["digest"] and row["difference"] == 0
        assert 0 < row["wall"] < 180 and 0 < row["observer"] < 420 and 0 < row["rss"] < 2048
        assert max(max(k[2:]) for k in q) == row["peak"] < 0.01
    return data


if __name__ == "__main__":
    x = compare(Path(sys.argv[1])) if len(sys.argv) > 1 else archived()
    print(json.dumps(x, indent=2))
