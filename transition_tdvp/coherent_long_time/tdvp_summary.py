"""Summarize all staged physical-site TDVP controls, runs and resource cutoffs."""

from functools import lru_cache
from math import comb, isfinite
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .tdvp_run import ROOT
from .tdvp import tn, channel, initial, scaled_length, identity, true_scaled_gap
from .tdvp_tail import main as tail


@lru_cache(None)
def entrance_distance(n, t):
    scale = scaled_length(n)
    rho = channel(initial(n), t)
    delta = scale * tn.distance(rho, tn.scale(identity(n), 1 / scale**2))
    row = sum(
        comb(n + 1, 2 * k) * np.exp(-4 * t * k) for k in range(1, (n + 1) // 2 + 1)
    )
    return delta / (1 + np.sqrt(1 + row)), delta / (1 + true_scaled_gap(n, t))


def read(path):
    d = json.load(gzip.open(path, "rt"))
    cc = d["case"]
    rs = d["rows"]
    ss = d["scores"]
    ok = [r for r in rs if r["kind"] in ("opening", "accepted")]
    recent = ok[-1] if ok else {}
    accepted = [r for r in ok if r["kind"] == "accepted"]
    stages = [r[key] for r in accepted for key in ("a", "b")]
    status = rs[-1]
    actual = [r["cp"] for r in ss if r.get("cp") is not None]
    upper = [r["s125_cp_upper"] for r in ss if r.get("s125_cp_upper") is not None]
    control = cc.get("integrator", "midpoint")
    new = cc.get("exact_source", False)
    name = path.name
    return dict(
        run=name,
        n=cc["n"],
        opening=cc["start"],
        requested=cc["stop"],
        h=cc["h"],
        chi=cc["chi"],
        work=cc["work"],
        integrator=control,
        exact_source=new,
        hermitian_source=cc.get("stable", False),
        pauli_gap=cc.get("pauli", False),
        polynomial=cc.get("polynomial", "binomial"),
        degree=cc["degree"],
        status=status["kind"],
        reason=status.get("reason", ""),
        attained=status["t"],
        steps=len(accepted),
        opening_cp_upper=ok[0]["cp_bound"] if ok else None,
        endpoint_cp=actual[-1] if actual else None,
        peak_sampled_cp=max(actual, default=None),
        opening_distance_to_stationary=ss[0].get("error_to_identity") if ss else None,
        opening_stationary_lower=entrance_distance(cc["n"], cc["start"])[0],
        opening_stationary_upper=entrance_distance(cc["n"], cc["start"])[1],
        endpoint_s125_upper=upper[-1] if upper else None,
        peak_s125_upper=max(upper, default=None),
        endpoint_bound=recent.get("cp_bound"),
        max_checkpoint_bound=max((r["cp_bound"] for r in ok), default=None),
        max_observed_excess=max(
            (a["cp"] - r["cp_bound"] for a, r in zip(ss, ok) if "cp" in a), default=None
        ),
        max_bond=max((r["bond"] for r in ok), default=None),
        max_source_bond=max((s["source_bond"] for s in stages), default=None),
        peak_frame=max((s["frame"] for s in stages), default=None),
        force_iterations=sum(s["iterations"] for s in stages),
        force_stages=len(stages),
        peak_forward=max((s["h_forward_bound"] for s in stages), default=None),
        numerical_seconds=d["seconds"],
        certificate_seconds=sum(r["certificate_seconds"] for r in accepted),
        scoring_seconds=d["scoring_seconds"],
        peak_worker_rss_bytes=d["peak_worker_rss_bytes"],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def audit(paths, summaries):
    """Compare every independently scored checkpoint with its own ledger entry."""
    counts = dict(
        cases=len(summaries),
        completed=0,
        censored=0,
        smooth_steps=0,
        dense_root_comparisons=0,
        s125_density_comparisons=0,
        saved_terminal_roots=0,
        damped_root_comparisons=0,
    )
    excess = dict(dense_root=0.0, s125_density=0.0, damped_root=0.0)
    with (ROOT / "damped.csv").open() as f:
        endpoints = {row["run"]: row for row in csv.DictReader(f)}

    def compare(label, value, limit):
        if not isfinite(value) or not isfinite(limit):
            raise ValueError(f"Nonfinite {label} comparison")
        excess[label] = max(excess[label], value - limit)

    for path, summary in zip(paths, summaries):
        with gzip.open(path, "rt") as f:
            data = json.load(f)
        counts["completed" if summary["status"] == "completed" else "censored"] += 1
        counts["smooth_steps"] += summary["steps"]
        nodes = {
            round(row["t"], 10): row
            for row in data["rows"]
            if row["kind"] in ("opening", "accepted")
        }
        for reference in data["scores"]:
            node = nodes[round(reference["t"], 10)]
            if "cp" in reference:
                compare("dense_root", reference["cp"], node["cp_bound"])
                counts["dense_root_comparisons"] += 1
            if "s125_scaled_density" in reference:
                ledger = (
                    node["seed_scaled_density"]
                    if node["kind"] == "opening"
                    else node["scaled_density_accum"]
                )
                compare("s125_density", reference["s125_scaled_density"], ledger)
                counts["s125_density_comparisons"] += 1
        endpoint = endpoints.get(path.name)
        if endpoint is not None:
            counts["saved_terminal_roots"] += 1
            final = data["scores"][-1]
            if "cp" in final and abs(final["t"] - float(endpoint["t"])) < 1e-9:
                compare(
                    "damped_root", final["cp"], float(endpoint["endpoint_cp_upper"])
                )
                counts["damped_root_comparisons"] += 1
    return dict(
        counts=counts,
        max_positive_excess=excess,
        comparison_tolerance=1e-9,
        passed=all(v <= 1e-9 for v in excess.values()),
    )


def main(plot=True):
    tail()
    paths = sorted(ROOT.glob("*.json.gz"))
    rows = [read(p) for p in paths]
    result = audit(paths, rows)
    with (ROOT / "audit.json").open("w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    if not result["passed"]:
        raise ValueError(f"Independent checkpoint exceeds its ledger: {result}")
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
        for n, t0, chi, h, ax0 in [
            (6, 0.25, 12, 0.05, ax[0]),
            (8, 0.5, 8, 0.05, ax[0]),
            (16, 1.25, 4, 0.2, ax[1]),
            (32, 1.5, 4, 0.25, ax[1]),
            (64, 2.0, 3, 0.5, ax[1]),
            (128, 3.5, 3, 0.5, ax[1]),
        ]:
            rr = [
                r
                for r in rows
                if r["n"] == n
                and r["opening"] == t0
                and r["h"] == h
                and r["chi"] == chi
                and r["status"] == "completed"
            ]
            if not rr:
                continue
            r = rr[-1]
            z = json.load(gzip.open(ROOT / r["run"], "rt"))
            hist = [s for s in z["rows"] if s["kind"] in ("opening", "accepted")]
            (line,) = ax0.semilogy(
                [s["t"] for s in hist],
                [s["cp_bound"] for s in hist],
                label=f"N={n}, χ={chi} bound",
            )
            ss = [s for s in z["scores"] if s.get("cp") is not None]
            if ss:
                ax0.semilogy(
                    [s["t"] for s in ss],
                    [max(s["cp"], 1e-16) for s in ss],
                    "--",
                    c=line.get_color(),
                    label=f"N={n} signed",
                )
            else:
                ss = [s for s in z["scores"] if s.get("s125_cp_upper") is not None]
                ax0.semilogy(
                    [s["t"] for s in ss],
                    [max(s["s125_cp_upper"], 1e-16) for s in ss],
                    "o",
                    ms=3,
                    c=line.get_color(),
                )
        for a in ax:
            a.set_xlabel("physical time")
            a.set_ylabel("signed error or upper bound")
            a.grid(alpha=0.2)
            a.legend(fontsize=7)
        ax[0].set_title("Small-chain independent root scores")
        ax[1].set_title("Native evolution; dots: S125 enclosures")
        fig.savefig(ROOT / "physical_site_tdvp.png", dpi=160)
        plt.close(fig)
    return rows


if __name__ == "__main__":
    main()
