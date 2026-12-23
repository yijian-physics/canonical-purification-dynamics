"""Fresh replays with the second frozen policy. Never select trials by reference feedback."""

import argparse, gzip, json, os, sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from . import historical, run
from .. import solver, refined

# Explicit replay scopes for nonpassing extended runs. Always retain the full
# physical list in the record. These controls can only disprove a full pass.
FIRST = (4, 13, 16, 19, 20, 21)
LEADING = (17, 18)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    assert all(os.environ[k] == "1" for k in run.tr.THREADS)
    sys.addaudithook(run.tr.ban_archives)
    group, idx = a.name.split("_")
    idx = int(idx)
    scale = group == "scale"
    with ExitStack() as stack:
        if group == "historical":
            stack.enter_context(patch.object(run.tr, "grid", lambda: [historical.CASE]))
            stack.enter_context(patch.object(run.tr, "scale_input", historical.supply))
        # The same measured driver and physical observers as in the first pass.
        stack.enter_context(patch.object(solver, "Adaptive", refined.Adaptive))
        stack.enter_context(patch.object(solver, "Policy", refined.Policy))
        if scale and idx in FIRST + LEADING:
            prepare = run.tr.scale_input

            def short(c):
                y, t, g, s = prepare(c)
                return y, t[:2], g, s

            stack.enter_context(patch.object(run.tr, "scale_input", short))
        if scale and idx in LEADING:
            seq = run.channels.sequence

            class Leading:
                """Iterate through eight channels without marking a complete clock."""

                def __init__(self, c, h):
                    self.terms = seq(c, h)

                def __len__(self):
                    return len(self.terms)

                def __iter__(self):
                    return iter(self.terms[:8])

            stack.enter_context(patch.object(run.channels, "sequence", Leading))
        record = run.simulate(group, idx, "new")
    if scale and idx in FIRST + LEADING:
        record["clocks"] = run.tr.grid()[idx].clocks()
        if record["status"] == "complete":
            record["status"] = "eight channels" if idx in LEADING else "first interval"
    record["method"] = "revised"
    modules = [
        Path(m.__file__).resolve()
        for m in tuple(sys.modules.values())
        if getattr(m, "__file__", None) and m.__file__.endswith(".py")
    ]
    record["hashes"] = {
        str(p.relative_to(run.ROOT)): run.digest(p) for p in modules if p.is_relative_to(run.ROOT)
    }
    record["hashes"]["local_cp_large/procrustes.py"] = run.digest(
        run.ROOT / "local_cp_large/procrustes.py"
    )
    out = a.out / "revised"
    out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(record, default=run.tr.encoding, separators=(",", ":"), allow_nan=False)
    with (out / (a.name + ".json.gz")).open("xb") as f:
        f.write(gzip.compress(blob.encode(), mtime=0))
    print(
        a.name,
        record["status"],
        record["check"][-1]["t"],
        len(record["prefix"]),
        max(r["upper"] for r in record["check"]),
        max((r["upper"] for r in record["prefix"]), default=0),
        round(record["total"], 2),
        round(record["observation"], 2),
        round(record["rss"], 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
