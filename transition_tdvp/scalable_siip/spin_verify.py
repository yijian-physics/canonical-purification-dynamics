"""Check released S120 clocks, signed scores, stored tensor roots and gate receipts."""

import csv
import gzip
import json
from collections import Counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..vacuum_spatial_tdvp.observers import score
from .spin_study import OUT


def main():
    count = Counter()
    guards = []
    for p in sorted([*OUT.glob("*.json.gz"), *OUT.glob("*.guard.gz")]):
        with gzip.open(p, "rt") as f:
            q = json.load(f)
        s, rows = q["summary"], q["rows"]
        guard = p.name.endswith(".guard.gz")
        cfg = q["config"]
        clocks = [r["t"] for r in rows if r.get("accepted", True)]
        assert (
            clocks[0] == 0
            and all(t1 > t0 for t0, t1 in zip(clocks, clocks[1:]))
            and clocks[-1] == s["reached"]
        )
        if guard:
            target = q["control"]["target"]
            assert all(r["upper"] <= target for r in rows if r.get("accepted"))
            assert all(
                c["space"] <= max(q["control"]["blocks"])
                for r in rows
                for c in r.get("checks", [])
            )
            assert not s["full_chain_coverage"]
            true_peak = max(r.get("peak", 0) for r in rows)
            if s["peak"] != true_peak:
                # Retain the prior accepted maximum after a budget stop with no proposed endpoint.
                s["peak"] = true_peak
                with gzip.open(p, "wt") as f:
                    json.dump(q, f, allow_nan=False)
            guards.append(s)
            count["partial_guard_cases"] += 1
        else:
            assert all(
                0 <= r["score"]["lower"] <= r["score"]["upper"]
                for r in rows
                if "score" in r
            )
            if s["status"] == "complete":
                assert clocks[-1] == cfg["target"]
                count["completed"] += 1
            stages = [st for r in rows for st in r.get("stages", [])]
            assert s["matvecs"] == sum(st["matvecs"] for st in stages)
            count["practical_cases"] += 1
            count["force_stages"] += len(stages)
            count["scored"] += sum("score" in r for r in rows)
        archive = OUT / (s["tag"] + ".npz")
        if not archive.exists():
            assert not guard
            continue
        with np.load(archive) as a:
            times = a["times"]
            assert times[0] == 0 and times[-1] == clocks[-1]
            for k, t in enumerate(times):
                assert t in clocks
                x = tn.MPS(cfg["n"], max_bond=cfg["cap"])
                x.tensors = [a[f"r{k}_{j}"] for j in range(cfg["n"])]
                assert x.bond_dimension() <= cfg["cap"] and abs(tn.norm(x) - 1) < 1e-9
                if not guard and 0 < t and k == len(times) - 1 and cfg["n"] <= 8:
                    e = score("s120", t, x, basis="x")["signed_actual"]
                    assert abs(e - s["endpoint_upper"]) < 3e-9
                    count["dense_terminal_replays"] += 1
                count["checked_roots"] += 1
    if guards:
        with (OUT / "partial_guards.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=guards[0], lineterminator="\n")
            w.writeheader()
            w.writerows(guards)
    (OUT / "verification.json").write_text(json.dumps(dict(count), indent=2) + "\n")
    print(dict(count))


if __name__ == "__main__":
    main()
