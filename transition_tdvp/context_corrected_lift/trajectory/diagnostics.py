"""Descriptive gate diagnostics on unique split factors, without counting shared forks twice."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import audit, revision
from .campaign import CASES, OUT, old


def factors(job):
    for row in job["A"]:
        if "loss4" in row:
            yield "A", row
    for b in job["branches"]:
        for row in b["B"]:
            if "loss4" in row:
                yield "B", row
        yield "P", b["probe"]["P"][-1]


def signal(r):
    chosen = next(
        q for q in r["queries"] if (q["left"], q["w"], q["r"]) == (r["left"], r["w"], r["picked"])
    )
    return dict(
        residual=chosen["residual"],
        check=chosen["check"],
        motion=chosen["motion"],
        max_gap=max(q["gap"] for q in r["queries"]),
    )


def auc(scores, labels):
    """Probability a missed gate has higher signal, splitting ties equally."""
    m = sum(labels)
    if m == 0 or m == len(labels):
        return ""
    ranks = rankdata(scores)
    return (ranks[labels].sum() - m * (m + 1) / 2) / (m * (len(labels) - m))


def diagnostics(data=OUT, initial=None):
    rows = []
    corrections = []
    observations = []
    for arm in ("lift", "correction", "fit", "combined", "ranked"):
        stream = []
        for i in range(len(CASES)):
            job = (
                audit.load(data, i, arm, "own")
                if initial is None
                else revision.choose(data, i, arm, "own", initial)
            )
            stream.extend(factors(job))
        assert Counter(k for k, r in stream) == (
            dict(B=365, P=184) if arm == "ranked" else dict(A=1270, B=365, P=184)
        )
        for stage in ("A", "B", "P"):
            for label, criterion in (
                ("all", lambda x: True),
                ("low", lambda x: x <= 1.0e-4),
                ("high", lambda x: x >= 0.1),
            ):
                group = [r for k, r in stream if stage == k and criterion(r["loss4"])]
                if not group:
                    continue
                observations.append(
                    dict(
                        arm=arm,
                        stage=stage,
                        group=label,
                        count=len(group),
                        worst_loss=max(r["loss4"] for r in group),
                        worst_best=max(r["best4"] for r in group),
                        support_exclusions=sum(
                            r["best4"] - audit.GUARD >= audit.LIMIT for r in group
                        ),
                        endpoint_guarded_max=max(r["error"] for r in group) + audit.GUARD,
                        endpoint_pass=sum(r["error"] + audit.GUARD < audit.LIMIT for r in group),
                        worst_actual=max((r["actual"] for r in group if "actual" in r), default=""),
                    )
                )
        if arm == "ranked":
            continue
        for stage in ("all", "A", "B", "P"):
            batch = [r for k, r in stream if stage == "all" or k == stage]
            labels = [r["actual"] + audit.GUARD >= audit.LIMIT for r in batch]
            for key in ("residual", "check", "motion", "max_gap"):
                x = [signal(r)[key] for r in batch]
                flags = [val > 0.002 for val in x]
                rows.append(
                    dict(
                        arm=arm,
                        stage=stage,
                        signal=key,
                        count=len(batch),
                        bad=sum(labels),
                        auc=auc(x, labels),
                        flags=sum(flags),
                        missed=sum(b and not f for b, f in zip(labels, flags)),
                        false_alarm=sum(f and not b for b, f in zip(labels, flags)),
                    )
                )
            if arm in ("correction", "combined"):
                f = [r["feedback"] for r in batch]
                corrections.append(
                    dict(
                        arm=arm,
                        stage=stage,
                        records=len(f),
                        attempted=sum(a["age"] > 0 for a in f),
                        accepted=sum(a["accepted"] for a in f),
                        rollback=sum(a["reason"] == "rollback" for a in f),
                        tiny=sum(a["reason"] == "tiny" for a in f),
                        resets=sum(a["age"] == 0 for a in f),
                        age=max(a["age"] for a in f),
                        query=max(a["r"] for a in batch),
                        reach=max(a["hi"] - a["lo"] for a in f),
                        bytes=max(a["bytes"] for a in f),
                        feedback_s=sum(a["seconds"] for a in f),
                        max_change=max(a.get("change", 0.0) for a in f),
                        max_defect=max(r["defect"] for r in batch),
                    )
                )
    old.save(data.parent / "factors.csv", observations)
    old.save(data.parent / "diagnostics.csv", rows)
    old.save(data.parent / "corrections.csv", corrections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=OUT)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    diagnostics(args.data, args.initial)
