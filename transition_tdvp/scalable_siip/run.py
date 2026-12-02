"""Run one guarded physical-site S-II-P trajectory and print its signed-error result."""

import argparse
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
import numpy as np


def options(value):
    data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("options must be a JSON object")
    return data


def prepare(args):
    if (
        not isfinite(args.time)
        or args.time <= 0
        or not isfinite(args.target)
        or args.target <= 0
    ):
        raise ValueError("--time and --target must be finite and positive")
    if {"T", "target", "continuous"} & (args.config.keys() | args.guard.keys()):
        raise ValueError(
            "set the horizon and tolerance with --time, --target and --continuous"
        )
    if args.model != "pump" and args.pump_sector:
        raise ValueError("--pump-sector is specific to the fermion pump")
    if args.model == "ring":
        from . import ring

        if args.guard:
            raise ValueError("ring certificate options belong in --config")
        cfg = replace(
            ring.Config(
                n=4,
                cap=4,
                work=8,
                h=0.005,
                order=2,
                iterations=8,
                arithmetic="outward",
                certificate_order=2,
                certificate_work=4,
                max_proposals=200,
            ),
            **args.config,
            T=args.time,
            target=args.target,
            continuous=args.continuous,
        )
        return (
            ring.evolve(cfg),
            cfg,
            {},
            ("outward dyadic" if cfg.arithmetic == "outward" else "binary64"),
            "ring channel",
        )
    if args.model == "pump":
        from . import pump

        cfg = replace(pump.Config(seconds=30.0), **args.config)
        if not args.pump_sector and not args.continuous:
            from .pump_certificate import guarded

            settings = dict(
                witness_work=24, retries=3, method="schmidt", anchor_span=0.0
            )
            if set(args.guard) - settings.keys():
                raise ValueError("unknown Gaussian witness option")
            settings.update(args.guard)
            if settings["method"] not in ("schmidt", "givens"):
                raise ValueError("unknown Gaussian witness method")
            return (
                guarded(cfg, [args.time], args.target, **settings),
                cfg,
                settings,
                "binary64",
                "Gaussian witness",
            )
    else:
        from . import spin

        cfg = replace(
            spin.Config(
                n=4, cap=8, work=16, window=3, factor_cap=8, metric="counter", rk=2
            ),
            **args.config,
            target=args.time,
        )
    from .control import Control, evolve

    checker = replace(
        Control(seconds=30.0),
        **args.guard,
        target=args.target,
        continuous=args.continuous,
    )
    return (
        evolve(args.model, cfg, args.time, checker),
        cfg,
        asdict(checker),
        "binary64",
        "physical channel",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "model",
        choices=("ring", "pump", "spin"),
        help="SWSSB ring, fermion pump or S120 spin chain",
    )
    p.add_argument(
        "--time", type=float, default=0.002, help="physical horizon (default 0.002)"
    )
    p.add_argument(
        "--target",
        type=float,
        default=0.01,
        help="signed Frobenius error ceiling (default 0.01)",
    )
    p.add_argument(
        "--config",
        type=options,
        default={},
        help="JSON model Config overrides, e.g. '{\"n\":4}'",
    )
    p.add_argument(
        "--guard",
        type=options,
        default={},
        help="JSON coherent checker options; see run.md",
    )
    p.add_argument(
        "--continuous",
        action="store_true",
        help="gate piecewise linear interpolation; pump uses the sector checker",
    )
    p.add_argument(
        "--pump-sector",
        action="store_true",
        help="use particle/hole blocks for pump instead of Gaussian witness",
    )
    p.add_argument(
        "--save-root",
        type=Path,
        help="write the last accepted numerical root and its time as NPZ",
    )
    args = p.parse_args(argv)
    try:
        steps, cfg, checker, arithmetic, guard_name = prepare(args)
    except (ValueError, TypeError) as exc:
        p.error(str(exc))
    reached = peak = 0.0
    root = None
    accepted = rejected = 0
    reason = ""
    try:
        for t, x, row in steps:
            if row["accepted"]:
                bound = (
                    row.get("linear_segment", row.get("segment_upper"))
                    if args.continuous
                    else None
                )
                if bound is None:
                    bound = row.get("upper", row.get("signed_upper"))
                if bound is None or not isfinite(bound):
                    raise ArithmeticError("accepted root without a finite signed bound")
                reached, root = t, x
                peak = max(peak, bound)
                accepted += int(t > 0)
            else:
                rejected += 1
                reason = row.get("reason", row.get("kind", "rejected"))
    except (ArithmeticError, ValueError, TimeoutError, np.linalg.LinAlgError) as exc:
        reason = str(exc)
    complete = root is not None and reached == args.time and peak <= args.target
    if args.save_root and root is not None:
        cores = root.a if args.model == "ring" else root.tensors
        archive = {f"site_{j}": c for j, c in enumerate(cores)}
        if args.model == "ring":
            archive.update({f"charge_{j}": q for j, q in enumerate(root.q)})
        with args.save_root.open("wb") as f:
            np.savez_compressed(f, model=args.model, t=reached, **archive)
    print(
        json.dumps(
            dict(
                model=args.model,
                status="complete" if complete else "unmet",
                reason="" if complete else reason or "target time not reached",
                reached=reached,
                horizon=args.time,
                target=args.target,
                peak_bound=peak if root is not None else None,
                scope="linear interpolant" if args.continuous else "stored endpoints",
                arithmetic=arithmetic,
                checker=guard_name,
                config=asdict(cfg),
                guard_options=checker,
                accepted_updates=accepted,
                rejections=rejected,
            ),
            allow_nan=False,
        )
    )
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
