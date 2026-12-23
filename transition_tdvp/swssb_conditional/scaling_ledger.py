"""Collect one row per measured large-ring configuration and emit exact replay commands."""

import argparse
import csv
import json
import shlex

from .scaling_observer import OUT


def signed_scores():
    rows = []
    for path in sorted(
        (*OUT.glob("scaling_reference_*.json"), *OUT.glob("scaling_score_*.json"))
    ):
        rec = json.loads(path.read_text())
        if not rec["rows"]:
            continue
        worst = max(rec["rows"], key=lambda row: row["estimate"])
        row = dict(
            profile=rec.get("root_profile", rec.get("profile")),
            reference=rec.get("reference")
            or f"population N{rec['n']} cap={rec['cap']} dt={rec['dt']} layout={rec.get('layout', 'folded')}",
            reference_refinement=rec.get("first_is_population", False),
            reached=rec["rows"][-1]["t"],
            observations=len(rec["rows"]),
            worst_time=worst["t"],
            peak_signed_estimate=worst["estimate"],
            peak_two_se_lower=worst["two_se_lower"],
            peak_two_se_upper=worst["two_se_upper"],
            samples_per_clock=worst["samples"],
            journal=path.name,
        )
        rows.append(row)
    if rows:
        with (OUT / "scaling_signed_summary.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def collect(emit_commands=False):
    rows = []
    for path in sorted(OUT.glob("scaling_n*.json")):
        cfg = json.loads(path.read_text())
        n, a, p, b, c, h = (
            cfg[k] for k in ("n", "alpha", "prep", "buffer", "cap", "dt")
        )
        left, right = b if isinstance(b, list) else (b, b)
        label = ",".join(map(str, b)) if isinstance(b, list) else str(b)
        t = cfg["horizon"]
        layout = cfg.get("layout", "folded")
        if emit_commands:
            args = [
                "python3",
                "-m",
                "transition_tdvp.swssb_conditional.scaling",
                n,
                a,
                p,
                label,
                c,
                h,
                "--time",
                t,
                "--layout",
                layout,
            ]
            if cfg.get("seam_factor", 1) != 1:
                args += ["--seam-factor", cfg["seam_factor"]]
            if cfg.get("all_steps", False):
                args += ["--all-steps"]
            if "_stop" in path.name:
                args += ["--stop"]
            print(shlex.join([str(x) for x in args]))
            continue
        name = cfg.get("snapshot_profile")
        block = []
        sign = []
        if name:
            for aux in OUT.glob(f"scaling_blocks_{name}*.json"):
                data = json.loads(aux.read_text())
                if data["trajectory"] == name:
                    block.extend((r["t"], r["lower"]) for r in data["rows"])
            aux = OUT / f"scaling_sign_{name}.json"
            if aux.exists():
                sign = [
                    (r["t"], r["signed_lcb"])
                    for r in json.loads(aux.read_text())["rows"]
                ]
        last = cfg["rows"][-1]
        row = dict(
            n=n,
            alpha=a,
            prep=p,
            buffer=label,
            left=left,
            right=right,
            cap=c,
            layout=layout,
            seam_factor=cfg.get("seam_factor", 1),
            dt=h,
            requested=t,
            reached=cfg["reached"],
            gates=last["gates"],
            swaps=last.get("swaps", 0),
            peak_count_lower=cfg["peak_lower_bound"],
            peak_block_lower=max((v for _, v in block), default=None),
            peak_sign_lower=max((v for _, v in sign), default=None),
            peak_signed_exact=cfg["signed_peak"],
            cpu_s=cfg["cpu_s"],
            wall_s=cfg["seconds"],
            process_rss_mib=cfg["process_rss_mib"],
            observer_s=cfg["observer_s"],
            journal=path.name,
        )
        for tol in (0.01, 0.001):
            fail = next(
                (
                    r["t"]
                    for r in cfg["rows"]
                    if r["count_lcb"] is not None and r["count_lcb"] > tol
                ),
                None,
            )
            other = min((t for t, v in block + sign if v > tol), default=None)
            resolved = min((x for x in (fail, other) if x is not None), default=None)
            score = cfg["signed_peak"]
            row[f"target_{tol}"] = (
                "failed"
                if resolved is not None or score is not None and score > tol
                else "passed"
                if score is not None and cfg["reached"] == t
                else "unresolved"
            )
            row[f"first_count_miss_{tol}"] = fail
            row[f"first_witness_miss_{tol}"] = resolved
        rows.append(row)
    if not emit_commands:
        with (OUT / "scaling_summary.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        signed_scores()
        print(len(rows), "large-ring configurations included")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--commands", action="store_true")
    collect(p.parse_args().commands)
