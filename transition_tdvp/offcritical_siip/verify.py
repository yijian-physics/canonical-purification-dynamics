"""Audit the published cases, rank bounds, and genuinely independent physics checks."""

import json
from collections import Counter
from math import isclose
import numpy as np
from . import comparison, spatial_rank
from .reference_study import OUT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_table(name, rows):
    saved = comparison.read(name)
    incoming = [
        {key: "" if v is None else str(v) for key, v in r.items()} for r in rows
    ]
    require(incoming == saved, ("stale table", name))


def physics():
    table = comparison.read("spatial_ranks.csv")
    grid = {
        (r["model"], int(r["n"]), float(r["gamma"]), float(r["t"])): r for r in table
    }
    require(len(grid) == len(table) == 300, "rank grid")
    for (model, n, gamma, t), r in grid.items():
        for label in ("pct", "permil", "tight"):
            necessary = r["necessary_" + label]
            sufficient = r["sufficient_" + label]
            if sufficient:
                require(
                    1 <= int(necessary) <= int(sufficient) <= int(r["rank_limit"]), r
                )
        lo = np.array(
            [float(r[f"floor_{k}"]) for k in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)]
        )
        hi = np.array(
            [
                float(r[f"ttsvd_upper_{k}"])
                for k in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)
            ]
        )
        require(
            np.all(np.diff(lo) <= 1e-14)
            and np.all(lo <= hi + 1e-14)
            and np.all(np.diff(hi) <= 1e-14),
            r,
        )
    for key in (
        ("spin", 8, 1.0, 0.125),
        ("pump", 64, 1.0, 0.5),
        ("pump", 16, 0.0, 8.0),
    ):
        q = spatial_rank.rank_profile(*key[:2], key[3], key[2])
        r = grid[key]
        for k in (4, 8, 16):
            require(
                isclose(q[f"floor_{k}"], float(r[f"floor_{k}"]), abs_tol=5e-12), key
            )
    for r in comparison.read("activity_matched_ranks.csv"):
        n = int(r["n"])
        t = float(r["t_on"])
        t0 = r["t_original"]
        if r["model"] == "pump":
            rates = spatial_rank.rates(n)
            holes = np.exp(-(1 + rates) * t).mean()
            if t0:
                require(abs(holes - np.exp(-rates * float(t0)).mean()) < 2e-12, r)
            else:
                require(holes <= 1 / n, r)
        else:
            require(float(t0) == 1.5 * t, r)
    finite = {
        (r["model"], r["gamma"], r["t"], r["buffer"]): r
        for r in comparison.read("bulk_cmi.csv")
        if r["observable"] == "finite_cmi"
    }
    residuals = []
    for r in comparison.read("gaussian_cmi.csv"):
        side = finite[("pump", r["gamma"], r["t"], r["buffer"])]
        error = abs(float(side["value"]) - float(r["cmi"]))
        require(error < max(5e-12, float(side["eps_scale"]) * 2), r)
        require(float(r["cmi"]) > 0 and float(r["quadrature_error"]) >= 0, r)
        if r["locality_upper"]:
            require(float(r["cmi"]) <= float(r["locality_upper"]), r)
        residuals.append(error)
    return dict(
        rank_profiles=len(table),
        replayed_rank_profiles=3,
        bulk_values=len(comparison.read("bulk_cmi.csv")),
        gaussian_quadratures=len(residuals),
        max_entropy_quadrature_discrepancy=max(residuals),
        equal_activity_pairs=len(comparison.read("activity_matched_ranks.csv")),
    )


def experiments():
    paths = comparison.trajectories()
    require(
        len({(r["case"], r["model"]) for r in paths}) == len(paths),
        "duplicate experiment labels",
    )
    same_table("trajectory_comparison.csv", paths)
    threshold = list(comparison.threshold_table(paths))
    same_table("accuracy_targets.csv", threshold)
    same_table("sampled_rank_ranges.csv", comparison.rank_summary())
    for r in paths:
        require(
            0 <= r["reached"] <= r["T"]
            and r["timed_seconds"] >= 0
            and r["offline_seconds"] >= 0,
            r,
        )
        for name in ("peak_lower", "peak_upper"):
            if r[name] is not None:
                require(np.isfinite(r[name]) and r[name] >= 0, r)
    for model, rate, high_n in [("ring", a, 64) for a in (0.15, 0.30, 0.80)] + [
        ("pump", 1.0, 64),
        ("spin", 1.0, 64),
    ]:
        subset = [r for r in paths if r["rate"] == rate and r["model"] == model]
        require(
            any(r["n"] == high_n and r["T"] >= 8 and r["complete"] for r in subset),
            ("no size stress", model, rate),
        )
        require(
            any(
                r["complete"]
                and r["T"] >= 8
                and r["peak_upper"] is not None
                and r["peak_upper"] <= 1e-3
                for r in subset
            ),
            ("no resolved path", model, rate),
        )
    counts = Counter(r["model"] for r in paths)
    return dict(
        cases=dict(counts),
        horizons_completed=sum(r["complete"] for r in paths),
        threshold_comparisons=len(threshold),
        recorded_steps=sum(r["steps"] for r in paths),
    )


def main():
    out = dict(
        physical_validation=physics(), trajectories=experiments(), status="passed"
    )
    for key, path in [
        ("pump", "pump_verification.json"),
        ("ring", "ring_verification.json"),
        ("spin", "spin/verification.json"),
    ]:
        out[key + "_archive"] = json.loads((OUT / path).read_text())
        if key == "ring":
            require(not out[key + "_archive"]["missing"], "missing ring cases")
    (OUT / "verification.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
