"""Run the replacement holdout on the same ranked adapter as the first seed."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    from ranked_runs import extra
else:
    from . import extra

SEED = 1031837

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with patch.object(extra, "SEED", SEED):
        extra.run("hold", args.out)
    folder = args.out / "new" / f"rotated_{SEED}"
    (folder / "holdout.sha256").write_text(extra.early.cross.digest(Path(__file__)) + "\n")
