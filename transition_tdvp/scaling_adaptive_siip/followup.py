"""Post-freeze controls after the five-site 12-step probe passed."""

import sys
from pathlib import Path
from unittest.mock import patch
import subprocess
from . import trials, trial_audit

OUT = Path(__file__).resolve().parent / "followup_data"
CASES = {
    "fixed12": dict(iterations=12),
    "cap32": dict(cap=32),
    "transport": dict(transport=True),
    "select": dict(select=2.0e-5),
}


def audit():
    with patch.object(trials, "OUT", OUT):
        rows = [trial_audit.get(("seven", k, 0, x)) for k, x in CASES.items()]
    trial_audit.save(OUT / "summary.csv", rows)
    print([(r["method"], r["passed"], r["upper"]) for r in rows])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        audit()
    elif sys.argv[1] == "run":
        for name in CASES:
            subprocess.run([sys.executable, "-B", "-m", __spec__.name, name], check=True)
        audit()
    else:
        with patch.object(trials, "OUT", OUT):
            trials.run(("seven", sys.argv[1], 0, CASES[sys.argv[1]]))
