"""Summarize branch-checked spatial continuations and tighten their physical gap."""

import csv
import gzip
import json
from math import sqrt

from .bridge import OUT
from .moment_root import identity_lower
from .replica import SpinClocks, spectral_moments
from .spin_spectrum import grouped_bounds
from .spin_strip import strip_bounds
from .tdvp import true_scaled_gap


def summarize():
    rows = []
    for p in sorted(OUT.glob("*.json.gz")):
        with gzip.open(p) as f:
            run = json.load(f)
        c = run["case"]
        n, t = c["n"], c["start"]
        checked = [r for r in run["rows"] if r["kind"] in ("accepted", "opening")]
        # The opening channel's lower spectral bound persists under any
        # subsequent positive unital step. It requires no reference evolution.
        floor = sqrt(max(grouped_bounds(n, t)[0], strip_bounds(n, t)[0]))
        bounds = []
        excess = []
        scores = {s["t"]: s for s in run["scores"]}
        for r in checked:
            ledger = r.get("seed_scaled_density", r.get("scaled_density_accum"))
            bounds.append(
                ledger / (r["lower"] + max(floor, true_scaled_gap(n, r["t"])))
            )
            if r["t"] in scores:
                excess.append(scores[r["t"]]["s125_scaled_density"] - ledger)
        assert max(excess, default=0.0) < 2e-10
        stationary_lower = float(
            identity_lower(spectral_moments(SpinClocks(n, t), 4)[1])
        )
        last = run["rows"][-1]
        rows.append(
            dict(
                file=p.name,
                n=n,
                start=t,
                stop=c["stop"],
                cap=c["chi"],
                h=c["h"],
                proposal_degree=checked[0]["source_degree"] if checked else None,
                sign_method="local blocks and transport"
                if "_block" in p.name
                else "transport",
                status=last["kind"],
                last_time=last["t"],
                failure=last.get("reason", ""),
                accepted_steps=sum(r["kind"] == "accepted" for r in run["rows"]),
                opening_scaled_lower=checked[0]["lower"] if checked else None,
                physical_scaled_lower_at_opening=floor,
                stationary_distance_lower=stationary_lower,
                max_original_signed=max((r["cp_bound"] for r in checked), default=None),
                endpoint_original_signed=checked[-1]["cp_bound"] if checked else None,
                max_signed_with_opening_gap=max(bounds, default=None),
                endpoint_signed_with_opening_gap=bounds[-1] if bounds else None,
                scored_checkpoints=len(scores),
                max_positive_independent_density_excess=max([0.0] + excess),
                evolution_seconds=run["evolution_seconds"],
                scoring_seconds=run["scoring_seconds"],
                peak_worker_rss_bytes=run["peak_worker_rss_bytes"],
            )
        )
    with (OUT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in summarize():
        print(r["file"], r["status"], r["last_time"], r["max_signed_with_opening_gap"])
