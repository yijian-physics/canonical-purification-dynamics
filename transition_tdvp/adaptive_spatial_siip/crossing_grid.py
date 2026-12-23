"""Physical clocks and budgets declared before the held-out tests."""

import argparse
import json
import subprocess
import sys


def grid():
    for n in 5, 7, 9:
        for v in 0.0, 0.5:
            budget = 120 if not v else {5: 180, 7: 360, 9: 1200}[n]
            yield [str(n), str(v), "--mode", "primary", "--seconds", str(budget)]
            if n < 9:
                config = json.dumps(dict(opening=0.0005, join=0.0005))
                yield [
                    str(n),
                    str(v),
                    "--mode",
                    "refined",
                    "--policy",
                    config,
                    "--limit",
                    "11",
                    "--seconds",
                    str(budget),
                    "--bridges",
                    "1",
                ]
    for n, v in [(5, 0.5), (7, 0.0)]:
        yield [str(n), str(v), "--mode", "long", "--seconds", "300", "--until", "8", "--spin-only"]
    for n, budget in [(17, 180), (33, 120), (65, 90)]:
        yield [str(n), "0", "--mode", "large", "--paired", "--seconds", "120"]
        yield [str(n), "0.5", "--mode", "stress", "--spin-only", "--seconds", str(budget)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode", nargs="?", choices=("primary", "refined", "large", "stress", "long", "all")
    )
    p.add_argument("--n", type=int)
    p.add_argument("--V", type=float)
    args = p.parse_args()
    for i, cmd in enumerate(grid()):
        if args.mode is None:
            print(i, cmd)
        elif (
            args.mode in (cmd[3], "all")
            and args.n in (int(cmd[0]), None)
            and args.V in (float(cmd[1]), None)
        ):
            subprocess.run(
                [sys.executable, "-m", "transition_tdvp.adaptive_spatial_siip.crossing", *cmd],
                check=True,
            )
