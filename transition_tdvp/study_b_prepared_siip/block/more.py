"""Pre-specified diagnostics supplemented by isolating the last Newton step."""

import sys
import subprocess
from . import run

EXTRA = {
    "s9v0.5": ["plain", "one", "two"],
    "s9v1.4": ["plain", "two"],
    "i9v1.4t0.85": ["plain", "two"],
}
TWO = dict(jacobi=False, steps=2)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        run.ARMS["two"] = TWO
        run.main()
    else:
        for key, arms in EXTRA.items():
            for arm in arms:
                if not run.dest(key, arm).exists():
                    subprocess.run(
                        [sys.executable, "-Bu", "-m", __package__ + ".more", key, arm], check=True
                    )
