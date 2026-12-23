"""Retain all censored short trials, rerun from the common input with a longer timer."""

import sys

from .design import WORK, grade, log, name, read
from .run import launch


def extend(c, D, k, profile):
    t = name(c, D, k)
    dst = name(c, D, k + "Scan")
    if not log(dst).exists():
        assert read(log(t))["stop"] in ("time", "budget")
        for path in (log, grade, lambda t: WORK / "snap" / t):
            if path(t).exists():
                assert not path(dst).exists()
                path(t).rename(path(dst))
    launch(c, D, k, profile)


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        c, d, k, p = spec.split(":")
        extend(c, int(d), k, p)
