"""Reconcile the raw stage and independently scored endpoint receipts."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np


OUT = Path(__file__).parent / "results"


def read(path):
    with gzip.open(path, "rt") as stream:
        obj = json.load(stream)
    summary = obj["summary"]
    rows = obj.get("rows", obj.get("records"))
    ac = [r for r in rows if r["accepted"]]
    times = [r["t"] for r in ac]
    if (
        times[0] != 0
        or any(t <= s for s, t in zip(times, times[1:]))
        or times[-1] != summary["reached"]
    ):
        raise ValueError(f"inconsistent accepted clocks in {path}")
    if "scores" in obj:
        model = "ring"
        if times != [z["t"] for z in obj["scores"]]:
            raise ValueError(f"missing scores in {path}")
        lower = upper = [z["signed"] for z in obj["scores"]]
    elif "signed_error" in ac[0]:
        model = "spin"
        lower = upper = [z["signed_error"] for z in ac]
    else:
        model = summary.get("model", "pump")
        lower = [r["score"]["lower"] for r in ac]
        upper = [r["score"]["upper"] for r in ac]
    if (
        not np.all(np.isfinite(upper))
        or not np.all(np.array(lower) <= upper)
        or min(lower) < 0
    ):
        raise ValueError(f"invalid signed-root score in {path}")
    peak = max(upper)
    reported = next(
        summary[k] for k in ("peak", "peak_error", "peak_upper") if k in summary
    )
    if not np.isclose(peak, reported, rtol=1e-12, atol=1e-14):
        raise ValueError(f"inconsistent maximum in {path}")
    stages = [s for r in rows for s in r["stages"] if not s.get("reused")]
    matvecs = sum(s["matvecs"] for s in stages)
    if matvecs != summary.get("matvecs", summary.get("actions")):
        raise ValueError(f"inconsistent operator count in {path}")
    horizon = summary.get("T", summary.get("horizon"))
    complete = times[-1] == horizon
    cfg = obj["config"]
    return dict(
        journal=str(path.relative_to(OUT)),
        model=model,
        sites=summary["n"],
        rate=summary.get("alpha", summary.get("gamma")),
        horizon=horizon,
        reached=times[-1],
        complete=complete,
        at_1pct=(
            "pass"
            if complete and peak <= 0.01
            else "miss"
            if max(lower) > 0.01
            else "unresolved"
            if complete
            else "incomplete"
        ),
        peak_lower=max(lower),
        peak_upper=peak,
        terminal_upper=upper[-1],
        worst_upper_time=times[np.argmax(upper)],
        accepted_endpoints=len(ac),
        state_cap=cfg["cap"],
        work_factor=cfg["work_factor"],
        opening_bond=next((r["bond"] for r in ac if r["kind"] == "opening"), None),
        peak_regular_bond=max(
            (r["bond"] for r in ac if r["kind"] == "step"), default=None
        ),
        peak_stored_bond=max(r["bond"] for r in ac),
        iterations=cfg["solver"]["iterations"],
        rtol=cfg["solver"]["rtol"],
        local_time_tol=cfg["atol"],
        forces=len(stages),
        above_rtol=sum(not s["converged"] for s in stages),
        matvecs=matvecs,
        evolution_s=summary.get("evolution_seconds", summary.get("seconds")),
        observer_s=summary.get("scoring_seconds", summary.get("observer_seconds")),
        process_rss_mib=summary.get(
            "combined_peak_rss_mib",
            summary.get("process_peak_mib", summary.get("peak_rss_mib")),
        ),
        evolution_rss_mib=summary.get("evolution_peak_rss_mib"),
        max_stored_root_bytes=summary.get("root_bytes"),
    )


def main():
    rows = [read(p) for p in sorted(OUT.rglob("*.json.gz"))]
    with (OUT / "trajectories.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        dict(
            journals=len(rows),
            passing=sum(r["at_1pct"] == "pass" for r in rows),
            complete=sum(r["complete"] for r in rows),
            accepted_observations=sum(r["accepted_endpoints"] for r in rows),
        )
    )


if __name__ == "__main__":
    main()
