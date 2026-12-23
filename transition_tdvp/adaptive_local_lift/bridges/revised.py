"""Apply the V2 policy through the original bridge harness. Never write into V1."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch

from ...scaling_adaptive_siip.cross import watchdog
from . import join, prepare
from .geometry import DATA

OUT = DATA.parent / "data_v2"
ARM = "refined"
JOBS = (
    ("exact", ARM),
    (ARM, ARM),
    ("legacy", ARM),
    ("ranked", ARM),
    (ARM, "legacy"),
    (ARM, "ranked"),
)
_POLICY, _RUNNER, _INPUTS = prepare.policy, prepare.runner, join.get_inputs


def policy(arm, n):
    if arm == ARM:
        from ..refined import Policy

        return Policy()
    return _POLICY(arm, n)


def runner(arm, n, initial=None):
    if arm == ARM:
        from ..refined import Adaptive

        return Adaptive(n, policy=policy(arm, n), y=initial)
    return _RUNNER(arm, n, initial)


def work(args):
    if args.out.resolve() == args.prior.resolve():
        raise ValueError("store revision trials separately")

    events = []

    def join_runner(arm, n, initial=None):
        model = runner(arm, n, initial)
        if arm == ARM:
            events.append(model.history)
        return model

    def inputs(cache, out, producer, n, t, exact):
        source = out if producer == ARM else args.prior
        return _INPUTS(cache, source, producer, n, t, exact)

    with (
        patch.object(prepare, "policy", policy),
        patch.object(prepare, "runner", runner),
        patch.object(join, "runner", join_runner),
        patch.object(join, "get_inputs", inputs),
    ):
        if args.job < 2:
            prepare.prepare(args.out, args.cache, ARM, args.n, args.job)
        else:
            producer, arm = JOBS[args.job - 2]
            join.joins(args.cache, args.out, producer, arm, args.n)
            if arm == ARM:
                directory = args.out / "joins" / f"{producer}-{arm}-{args.n}"
                assert all(len(log) == 1 for log in events)
                history = [h[0] for h in events]
                (directory / "queries.json").write_text(
                    json.dumps(history, indent=2, default=lambda x: x.item()) + "\n"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, choices=(5, 7))
    p.add_argument("cache", type=Path)
    p.add_argument("--prior", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--job", type=int, choices=range(2 + len(JOBS)))
    args = p.parse_args()
    if args.job is None:
        for i in range(2 + len(JOBS)):
            subprocess.run(
                [sys.executable, "-Bu", "-m", __spec__.name, *sys.argv[1:], "--job", str(i)],
                check=True,
            )
    else:
        threading.Thread(target=watchdog, daemon=True).start()
        work(args)
