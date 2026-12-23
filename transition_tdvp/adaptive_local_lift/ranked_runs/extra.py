"""Run the 65-site short comparison or an isolated held-out spin trajectory."""

import argparse
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    import early
else:
    from . import early

SEED = 829617
BUDGET = {**early.BUDGET, 65: 90.0}


def run(case, work):
    if case == "65":
        with patch.dict(early.BUDGET, BUDGET):
            path = work / "new" / "early_65"
            early.run(65, path)
    else:
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == early.PIN
        assert not subprocess.check_output(["git", "status", "--porcelain"])
        from transition_tdvp import compact_siip
        from transition_tdvp.scaling_adaptive_siip import cross

        entries = cross.cases

        def cases():
            yield from entries()
            yield f"rotated_{SEED}", dict(seed=SEED, seconds=180.0)

        path = work / "new" / f"rotated_{SEED}"
        with (
            patch.object(compact_siip, "scaling", early.ranked),
            patch.object(cross, "cases", cases),
        ):
            cross.run("candidate", path.name, work / "new", work / "cache-new")
    (path / "adapter.sha256").write_text(early.cross.digest(Path(__file__)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=("65", "hold"))
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.case, a.out)
