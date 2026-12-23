"""Fresh process blocks in forward/reverse/forward order."""

import subprocess
import sys


def jobs():
    for rep in range(3):
        for n, arms in [
            (7, ["4-6-32", "new", "3-4-8"]),
            (17, ["4-6-32", "new", "4-6-8", "4-5-8"]),
            (5, ["4-4-16", "new", "3-4-8"]),
        ]:
            for arm in arms if rep != 1 else reversed(arms):
                yield [
                    sys.executable,
                    "-Bu",
                    "-m",
                    __package__ + ".replay",
                    str(n),
                    ".5",
                    arm,
                    "--end",
                    ".01",
                    "--tag",
                    f"{n}_{rep}_{arm}",
                    "--group",
                    "pairs",
                ] + (["--rotated"] if n == 7 else [])


if __name__ == "__main__":
    for job in jobs():
        subprocess.run(job, check=True)
