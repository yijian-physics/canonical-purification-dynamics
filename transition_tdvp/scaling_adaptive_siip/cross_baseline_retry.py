"""Use only when a nine-site job reaches the 1200 s budget.

The original MINRES function receives unchanged arguments. Retain its
already measured unshifted residual and RHS for each solved correction.
"""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))

from unittest.mock import patch
import cross
from cross_forces import run


def replay():
    previous = cross.adaptive.solve
    trace = []

    def observed(*args, **kwargs):
        x, log = previous(*args, **kwargs)
        trace.append(dict(log))
        return x, log

    root = cross.ROOT / "cross_base" / "extended"
    key = "primary_9_0.5"
    with patch.object(cross.adaptive, "solve", observed):
        force = cross.adaptive.Runner.force

        def measured(self, x, target=None):
            out = force(self, x, target)
            assert len(trace) == 1
            row = trace.pop()
            self.info.setdefault("details", []).append(
                dict(
                    iterations=row["iterations"],
                    matvecs=row["matvecs"],
                    rel=row["relative_residual"],
                    source_norm=row["source_norm"],
                    negative=row["negative_curvature"],
                    rtol=2e-5,
                    ranks=[],
                )
            )
            return out

        with patch.object(cross.adaptive.Runner, "force", measured):
            run("baseline", key, root, Path("/private/tmp"), extended=True)
    (cross.folder(root, key) / "retry.sha256").write_text(cross.digest(Path(__file__)) + "\n")


if __name__ == "__main__":
    replay()
