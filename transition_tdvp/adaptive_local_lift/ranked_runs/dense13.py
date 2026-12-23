"""Use the dense observer at six cells with bounded reference output rank.

The dense_target observer already measures the Frobenius difference between
the original dense reference root and its re-expanded train. The entire
output truncation error therefore remains in the recorded radius.
"""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    import early
else:
    from . import early

original = early.basis.to_tt


def bounded(y, tol):
    cores = original(y, tol=max(tol, 1.0e-7))
    if max(x.shape[-1] for x in cores) > 128:
        cores, _ = early.reference.coupled.truncate(cores, 0.0, 128)
    return cores


def target(t, done=0, partial=0.0):
    with patch.object(early.basis, "to_tt", bounded):
        return early.reference.dense_target(6, t, done, partial)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    path = p.parse_args().out / "new" / "early_13"
    with patch.object(early.basis, "to_tt", bounded):
        early.run(13, path)
    (path / "adapter.sha256").write_text(early.cross.digest(Path(__file__)) + "\n")
