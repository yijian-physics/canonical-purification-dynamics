"""Compare native S-II-P ring runs against identical settings at the transition reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

from ..scalable_siip import ring_rational
from ..scalable_siip import ring_study as archive

OUT = Path(__file__).with_name("results")
RATES = (0.15, 0.30, 0.80)
CRITICAL = 0.44


def design():
    """Group, case key, exact config, optional identical archived case key."""
    old = dict(archive.cases())
    for n in (6, 8, 12):
        for h in (0.16, 0.08):
            for a in (*RATES, CRITICAL):
                ref = f"path_{n}_{a}_{h}"
                cfg = replace(old[f"path_{n}_0.44_{h}"], alpha=a)
                yield "matched", ref, cfg, ref if ref in old else None
    for n in (16, 32, 64):
        for a in (*RATES, CRITICAL):
            ref = f"large_{n}"
            yield (
                "fixed",
                f"fixed_{n}_{a}",
                replace(old[ref], alpha=a),
                ref if a == CRITICAL else None,
            )
    for n in (6, 32, 64):
        for a in (*RATES, CRITICAL):
            ref = f"fusedproof_{n}"
            yield (
                "startup",
                f"startup_{n}_{a}",
                replace(old[ref], alpha=a),
                ref if a == CRITICAL else None,
            )
    for a in (*RATES, CRITICAL):
        ref = "leanproof_0.12"
        yield (
            "guard",
            f"guard_6_{a}",
            replace(old[ref], alpha=a, max_proposals=150)
            if a != CRITICAL
            else old[ref],
            ref if a == CRITICAL else None,
        )
    for block in (4, 5):
        yield (
            "signwindow",
            f"signwindow_{block}",
            replace(old["leanproof_0.12"], alpha=0.15, max_proposals=150),
            None,
        )
    for n in (8, 10, 12):
        for a in (*RATES, CRITICAL):
            cfg = replace(
                archive.BASE,
                n=n,
                alpha=a,
                cap=16,
                work=24,
                iterations=32,
                visits=384,
                metric="product",
                fused=True,
                h=0.20,
            )
            yield "budget", f"budget_{n}_{a}", cfg, None
    for n, h in ((12, 0.14), (14, 0.22), (14, 0.14), (16, 0.22)):
        ref = f"fused_{n}_{h}"
        for a in (*RATES, CRITICAL):
            yield (
                "resolved",
                f"resolved_{n}_{a}_{h}",
                replace(old[ref], alpha=a),
                ref if a == CRITICAL else None,
            )


def execute(item):
    group, name, cfg, archived = item
    if archived:
        return
    # Reuse the earlier evolution and observer without writing into that archive.
    with ExitStack() as stack:
        stack.enter_context(patch.object(archive, "OUT", OUT))
        if group == "signwindow":
            block = int(name.rsplit("_", 1)[-1])
            stack.enter_context(
                patch.object(
                    ring_rational,
                    "minimum",
                    partial(ring_rational.minimum, block=block),
                )
            )
        archive.run((name, cfg))


def locate(item):
    _, name, _, archived = item
    where = archive.OUT if archived else OUT
    return where / f"ring_{archived or name}.json.gz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = [
        row
        for row in design()
        if not args.groups or row[0] in args.groups or row[1] in args.groups
    ]
    if not cases:
        parser.error("No matching group or case")
    if args.workers == 1:
        for row in cases:
            execute(row)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(execute, cases))
