"""Finite-size test at fixed x=(1-2p)^2 N^(7/8), with an independent solve per size."""

import argparse
import csv
import json
from pathlib import Path
from run import invoke, CODE, SIZES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists():
        parser.error("Use a new output directory")
    (dest / "logs").mkdir(parents=True)
    with (dest / "matched.csv").open("w", newline="") as f:
        writer = None
        for base in (0.48, 0.45):
            for n in sorted(set(args.sizes)):
                p = 0.5 - (0.5 - base) * (256 / n) ** (7 / 16)
                if p < 0.40:  # N=32 on the second curve is outside the chosen continuation range.
                    continue
                tag = f"p{round(100*base)}_n{n}"
                folder = dest / tag
                invoke(
                    dest,
                    tag,
                    CODE / "zsolve.py",
                    "--n",
                    n,
                    "--p",
                    p,
                    "--cap",
                    48,
                    "--lowmem",
                    "--out",
                    folder,
                )
                info = json.loads((folder / "checks.json").read_text())
                with (folder / "measurements.csv").open() as inp:
                    row = next(
                        r
                        for r in csv.DictReader(inp)
                        if r["kind"] == "center" and float(r["frac"]) == 0.125
                    )
                result = dict(
                    x_fixed=round((1 - 2 * p) ** 2 * n**0.875, 6),
                    n=n,
                    p=p,
                    **{k: row[k] for k in ["T", "XXratio", "DcenterRatio", "window4max"]},
                    last_delta=info["last_displacement"],
                    C0=row["C0"],
                    G=row["G"],
                    deficit=1 - float(row["T"]),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=result)
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
                print(tag, "T", result["T"], "warnings", info["diagnostic_warnings"])


if __name__ == "__main__":
    main()
