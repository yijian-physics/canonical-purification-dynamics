"""Tabulate physical-site pump trajectories and independent bond-error floors."""

import csv
from functools import lru_cache
import json
import numpy as np
from .pump_runs import OUT
from ..coherent_long_time.pump import PumpRoot, basis_rows
from ..coherent_long_time.pump_schmidt import cut_minorities, cut_lower_bound


@lru_cache(None)
def cut_spectrum(n, t):
    root = PumpRoot.vacuum(n).advance(t)
    u = basis_rows(n, np.arange(n))
    a, b = root.pairs()
    doubled = np.zeros((2 * n, n))
    doubled[::2] = u * b
    doubled[1::2] = u * a
    return cut_minorities(doubled)


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize():
    summaries = []
    points = []
    for path in sorted(OUT.glob("n*.json")):
        run = json.loads(path.read_text())
        c = run["case"]
        events = run["events"]
        arm = (
            "real-space lift"
            if c["correction"] == 0
            else "direct projected source"
            if c.get("exact")
            else "compressed projected source"
        )
        case = dict(
            file=path.name,
            n=c["n"],
            cap=c["cap"],
            iterations=c["correction"],
            arm=arm,
            stream=bool(c.get("fast")),
            dark_retract=bool(c.get("dark")),
            ds=c["ds"],
            opening=c["opening"],
            stop=c["stop"],
            trust=c.get("trust"),
            max_dt=c.get("max_dt"),
        )
        for v in events:
            lower = (
                cut_lower_bound(cut_spectrum(c["n"], v["t"]), c["cap"])
                if v["t"] > 0
                else 0.0
            )
            if v["signed_upper"] + 2e-10 < lower:
                raise ValueError("observed error conflicts with cut floor")
            points.append(
                dict(
                    **case,
                    t=v["t"],
                    steps=v["steps"],
                    signed_actual=v["signed_actual"],
                    signed_lower=v["signed_lower"],
                    signed_upper=v["signed_upper"],
                    single_cut_floor=lower,
                    relative_projected_before=v.get("max_stage_relative_before"),
                    relative_projected_after=v.get("max_stage_relative_after"),
                    relative_with_cut_and_radial_upper=v.get(
                        "max_stage_effective_upper"
                    ),
                    evolution_seconds=v["elapsed"],
                    scoring=v["method"],
                )
            )
        e = events[-1]

        def at(t, key):
            return next((v[key] for v in events if v["t"] == t), None)

        summaries.append(
            dict(
                **case,
                reached=e["t"],
                failure=run["failure"],
                steps=e["steps"],
                early_upper=max(v["signed_upper"] for v in events if v["t"] <= 0.1),
                transient_upper=max(v["signed_upper"] for v in events if v["t"] <= 1.0),
                peak_upper=max(v["signed_upper"] for v in events),
                endpoint_lower=e["signed_lower"],
                endpoint_upper=e["signed_upper"],
                at_opening=at(c["opening"], "signed_upper"),
                at_point1=at(0.1, "signed_upper"),
                at1=at(1.0, "signed_upper"),
                at8=at(8.0, "signed_upper"),
                at16=at(16.0, "signed_upper"),
                last_cut_floor=points[-1]["single_cut_floor"],
                elapsed=run["evolution_seconds"],
                reference_seconds=run["scoring_seconds"],
                peak_rss_bytes=run["peak_rss_bytes"],
            )
        )
    table(OUT / "summary.csv", summaries)
    table(OUT / "checkpoints.csv", points)
    return summaries


if __name__ == "__main__":
    for row in summarize():
        print(row["file"], row["reached"], row["peak_upper"])
