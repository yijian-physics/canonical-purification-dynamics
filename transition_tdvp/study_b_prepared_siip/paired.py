"""Cold alternating pairs with the fastest verified comparison from the baseline runs."""

from pathlib import Path
import subprocess, sys
from .driver import HERE

PAIRS = {
    "s9v0.5": "stock",
    "i7v1.4t0.85": "trial",
    "i9v1.4t0.85": "relaxed",
    "l7v0.5k6": "tuned",
    "l9v0.5k6": "tuned",
}


def jobs():
    for key, base in PAIRS.items():
        for r in range(3):
            for arm in [base, "projected"] if r != 1 else ["projected", base]:
                yield f"paired/{key}-{r}-{arm}", key, arm


if __name__ == "__main__":
    for job in jobs():
        subprocess.run([sys.executable, "-Bu", "-m", __package__ + ".driver", *job], check=True)
