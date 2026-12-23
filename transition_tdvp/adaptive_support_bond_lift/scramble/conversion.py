"""Audit independent nine-site TT-SVD exports against a common dense paired root.

A fresh process can give a different TT hash at the same precision. Sample
argument lengths and keep the complete export evidence. No solver is run.
"""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import threading

from . import frames
from .baseline import HERE, old


def duplicate(seed):
    rows = []
    for f, d, _, _, e in frames.frames("matched", "preserve", seed):
        if d in (0, 16):
            rows.append(
                dict(
                    seed=seed,
                    d=d,
                    setup_digest=old.digest(f.raw),
                    dense=sha256(f.x[0].tobytes()).hexdigest(),
                    conversion=e,
                )
            )
    return rows


def pairs(path=HERE):
    ids = {}
    for stage in ("extra", "timing"):
        for s in old.read(path / f"{stage}.jsonl.gz"):
            if s["case"] == "matched" and s["mode"] == "preserve" and s["d"] in (0, 16):
                ids[s["seed"], s["d"], s["setup_digest"]] = s["conversion"]
    return ids


def main():
    if len(sys.argv) > 1:
        threading.Thread(target=old.watchdog, daemon=True).start()
        print(json.dumps(duplicate(int(sys.argv[1]))))
        return
    ids = pairs()
    runs = []
    for seed in frames.SEEDS:
        wanted = {k for k in ids if k[0] == seed}
        for count in range(8):
            cmd = [sys.executable, "-Bu", "-m", __spec__.name, str(seed)] + ["export"] * count
            out = json.loads(subprocess.check_output(cmd))
            for r in out:
                wanted.discard((seed, r["d"], r["setup_digest"]))
            runs.append(dict(extra=count, results=out))
            print(seed, count, len(wanted), flush=True)
            if not wanted:
                break
    payload = dict(driver=sha256(Path(__file__).read_bytes()).hexdigest(), exports=runs)
    (HERE / "conversion.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(audit())


def audit(path=HERE):
    data = json.loads((path / "conversion.json").read_text())
    assert data["driver"] == sha256(Path(__file__).read_bytes()).hexdigest()
    wanted = pairs(path)
    checks = {}
    for run in data["exports"]:
        for r in run["results"]:
            k = (r["seed"], r["d"])
            assert checks.setdefault(k, r["dense"]) == r["dense"]
            tag = (*k, r["setup_digest"])
            if tag in wanted:
                assert r["conversion"] == wanted.pop(tag)
            assert r["conversion"] < 1.0e-12
    assert len(checks) == 6 and not wanted, wanted
    return max(q["conversion"] for u in data["exports"] for q in u["results"])


if __name__ == "__main__":
    main()
