"""Aggregate signed bounds, positive Gram trials and outward late-time controls."""

import csv
import json
from pathlib import Path
from time import perf_counter
from .spin import stationary_root
from . import spin_gram_run, spin_run, spin_target

BASE = Path(__file__).parent
OUT = BASE / "results"


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(
            stream,
            dict.fromkeys(key for row in rows for key in row),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def main():
    rows = []
    for group in ("spin", "spin_gram", "spin_targets"):
        for p in sorted((OUT / group).glob("*.json")):
            r = json.loads(p.read_text())
            if r.get("status") == "failed":
                c = r["case"]
                rows.append(
                    dict(
                        group=group,
                        source=p.name,
                        n=c["n"],
                        t=c["t"],
                        degree=c["degree"],
                        cap=c["cap"],
                        reason=r["reason"],
                    )
                )
                continue
            a = r.get("case", {})
            rows.append(
                dict(
                    group=group,
                    source=p.name,
                    n=r["n"],
                    t=r["t"],
                    degree=r.get("degree"),
                    cap=a.get("cap", r.get("cap", r.get("factor_bond"))),
                    method=r["method"],
                    root_bond=r["root_bond"],
                    target=r.get("target"),
                    target_status=r.get("status"),
                    upper=r["cp_bound"],
                    signed=r.get("signed"),
                    residual=r.get("proxy_square_residual", r.get("density_rms")),
                    error_excess=(
                        r["signed"] - r["cp_bound"] if "signed" in r else None
                    ),
                    seconds=r.get("wall", r.get("seconds")),
                    worker_peak_mib=r.get(
                        "worker_peak_bytes", r.get("process_peak_bytes", 0)
                    )
                    / 2**20,
                )
            )
    expected = {
        "spin": len(spin_run.design()),
        "spin_gram": len(list(spin_gram_run.specs())),
        "spin_targets": len(list(spin_target.specs())),
    }
    counts = {name: sum(r["group"] == name for r in rows) for name in expected}
    if counts != expected:
        raise ValueError(f"Expected completed run counts {expected}, found {counts}")
    write_csv(OUT / "spin_summary.csv", rows)
    cuts = []
    for n in (64, 256, 1024, 4096):
        for t in (2.0, 4.0, 8.0, 16.0, 32.0):
            start = perf_counter()
            x, upper = stationary_root(n, t)
            cuts.append(
                dict(
                    n=n,
                    t=t,
                    root_bond=1,
                    physical_tensors=len(x),
                    outward_signed_bound=upper,
                    seconds=perf_counter() - start,
                )
            )
    write_csv(OUT / "spin_stationary.csv", cuts)
    valid = [r for r in rows if "signed" in r and r["signed"] is not None]
    violations = [r for r in valid if r["error_excess"] > 1e-10]
    info = dict(
        runs=len(rows),
        small_scored=len(valid),
        error_violations_above_1e_10=len(violations),
        maximum_float_excess=max(r["error_excess"] for r in valid),
        group_counts=counts,
        selected_target_passes=sum(r.get("target_status") == "pass" for r in rows),
        selected_target_misses=sum(
            r.get("target_status") == "unresolved" for r in rows
        ),
    )
    (OUT / "spin_checks.json").write_text(json.dumps(info, indent=2) + "\n")
    if violations:
        raise AssertionError(violations[0])
    print(info)


if __name__ == "__main__":
    main()
