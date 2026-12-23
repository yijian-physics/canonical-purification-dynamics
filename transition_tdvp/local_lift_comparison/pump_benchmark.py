"""Compare local vacuum-pump circuits at every physical endpoint through T."""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import pump_gaussian as gaussian
from .pump import clocks
from ..offcritical_siip.pump import reference
from .pump_channels import ChannelLift
from .pump_sweep import prepare


@dataclass(frozen=True)
class Case:
    method: str
    n: int
    gamma: float
    width: int  # r for angles, W for channel and preparation
    padding: int = 0
    substeps: int = 1
    dt: float = 0.25
    horizon: float = 8.0
    order: str = "sites-first"

    def __post_init__(self):
        if self.method not in ("angle", "channel", "prepare"):
            raise ValueError("unknown method")
        if self.method != "angle" and self.substeps != 1:
            raise ValueError("angle subdivisions require the angle method")
        if self.method == "prepare" and self.padding:
            raise ValueError("the preparation sweep uses no padding")
        if self.method != "channel" and self.order != "sites-first":
            raise ValueError("channel ordering requires the channel method")
        if not 1 <= self.width <= self.n:
            raise ValueError("window must fit in the chain")
        if self.method == "angle" and self.width == self.n:
            raise ValueError("angle radius must be smaller than the chain")

    @property
    def solve_sites(self):
        if self.method == "angle":
            return min(self.n, 2 * (self.width + self.padding) + 1)
        return min(self.n, self.width + 2 * self.padding)


def score(frame, t, gamma):
    """Offline observer using the existing full-chain cosine-mode root."""
    n = frame.shape[1]
    target = reference(n, t, gamma).slater_orbitals()
    target = np.vstack((target[::2], target[1::2]))
    defect = float(np.linalg.norm(frame.T @ frame - np.eye(n)))
    if not np.isfinite(defect) or defect > 1e-8:
        raise ArithmeticError(f"loss of orthogonality at {t}: {defect}")
    error = gaussian.signed_error(frame, target)
    if not np.isfinite(error):
        raise ArithmeticError(f"invalid root distance at {t}")
    return error, defect


def run(case, observe=True):
    """Time setup + application separately from the full-chain observer."""
    n, g, w = case.n, case.gamma, case.width
    start = process_time()
    x = gaussian.vacuum(n)
    if case.method == "channel":
        solver = ChannelLift(n, g, w, case.padding, case.order)
    cpu = process_time() - start
    gates = observer_cpu = 0
    t0 = 0.0
    rows = [dict(t=t0, error=0.0, orthogonality=0.0)]
    for t in clocks(case.horizon, case.dt):
        start = process_time()
        if case.method == "angle":
            gates += gaussian.advance(x, g, t0, t, w, case.padding, case.substeps)
        elif case.method == "channel":
            gates += solver.advance(x, t - t0)
        else:
            # A separate snapshot preparation, never counted as time evolution.
            x = prepare(n, g, t, w)
            gates += n
        cpu += process_time() - start
        t0 = t
        if observe:
            start = process_time()
            error, defect = score(x, t, g)
            observer_cpu += process_time() - start
            rows.append(dict(t=t, error=error, orthogonality=defect))
    summary = dict(**asdict(case), solve_sites=case.solve_sites, gates=gates, cpu_s=cpu)
    if case.method != "channel":
        summary["order"] = ""
    if observe:
        worst = max(rows, key=lambda r: r["error"])
        summary.update(
            endpoints=len(rows), peak=worst["error"], worst_t=worst["t"],
            terminal=rows[-1]["error"], max_defect=max(r["orthogonality"] for r in rows),
            observer_cpu_s=observer_cpu,
        )
    return summary, rows, x


def cases():
    """Keep failures, matched controls, refinement and intermediate rates."""
    for n in (32, 64, 128, 256):
        for gamma in (0.0, 1.0):
            for r in ((5, 6) if n != 64 else range(1, 10)):
                yield Case("angle", n, gamma, r, 2)
            yield Case("angle", n, gamma, 8, 2, 2)
            for w in ((7, 9) if n != 64 else range(2, 13)):
                yield Case("prepare", n, gamma, w)
            yield Case("channel", n, gamma, 16, 2)
    for gamma in (0.0, 1.0):
        for r in (5, 8):
            for ss in (2, 4):
                yield Case("angle", 64, gamma, r, 2, ss)
            yield Case("angle", 64, gamma, r, 2, 2, 0.125)
            yield Case("angle", 64, gamma, r, 0, 2)
        for w in (8, 12, 14, 18):
            yield Case("channel", 64, gamma, w, 2)
        yield Case("channel", 64, gamma, 16, 2, dt=0.125)
    for n, widths in ((64, (54, 55, 62, 63)), (128, (96, 97, 123, 124))):
        for w in widths:
            yield Case("prepare", n, 0.0, w)
    for g in (0.05, 0.25, 0.5, 2.0):
        yield Case("angle", 64, g, 5, 2)
        yield Case("prepare", 64, g, 7)
    yield Case("channel", 64, 1.0, 16, 2, order="bonds-first")
    yield Case("channel", 64, 1.0, 16, 0)
    for g in (0.0, 1.0):
        yield Case("angle", 256, g, 9, 2, 3)
        yield Case("prepare", 256, g, 10)
        yield Case("channel", 256, g, 18, 2)
        for w in (4, 6, 8):
            yield Case("channel", 8, g, w, 0, order="bonds-first")


def benchmark(out):
    out.mkdir(exist_ok=True, parents=True)
    summaries, history = [], []
    for i, case in enumerate(dict.fromkeys(cases())):
        summary, rows, _ = run(case)
        summaries.append(dict(case=i, **summary))
        history.extend(dict(case=i, **r) for r in rows)
        print(i, case, summary["peak"], flush=True)
    for name, items in (("summary", summaries), ("trajectory", history)):
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grid", type=Path, metavar="DIRECTORY", help="write both benchmark tables")
    cli.add_argument("--method", choices=("angle", "channel", "prepare"), default="angle")
    cli.add_argument("--n", type=int, default=64)
    cli.add_argument("--gamma", type=float, default=1.0)
    cli.add_argument("--width", type=int, help="angle radius, or physical gate width for other methods")
    cli.add_argument("--padding", type=int)
    cli.add_argument("--substeps", type=int, default=1)
    cli.add_argument("--order", choices=("sites-first", "bonds-first"), default="sites-first")
    cli.add_argument("--dt", type=float, default=0.25)
    cli.add_argument("--horizon", type=float, default=8.0)
    cli.add_argument("--save", type=Path, help="save terminal frame and JSON run record to .npz")
    cli.add_argument("--no-score", action="store_true", help="skip all global observer work")
    args = cli.parse_args()
    if args.grid:
        if args.no_score or args.save:
            cli.error("--grid requires scoring and writes CSV only")
        benchmark(args.grid)
        return
    if args.width is None:
        args.width = {"angle": 5, "channel": 16, "prepare": 7}[args.method]
    if args.padding is None:
        args.padding = 0 if args.method == "prepare" else 2
    case = Case(**{f.name: getattr(args, f.name) for f in fields(Case)})
    summary, rows, frame = run(case, observe=not args.no_score)
    if args.save:
        np.savez_compressed(
            args.save, frame=frame, summary=json.dumps(summary),
            history=json.dumps([] if args.no_score else rows),
        )
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
