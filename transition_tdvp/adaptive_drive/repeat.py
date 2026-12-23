"""Two additional independent timings for each eligible configuration.

Only digest-identical traces can reuse the original offline grades.
"""

import sys
from .design import CASES, POLICIES, read, tag, raw, graded
from .launch import launch


def passed(c, k):
    t = tag(c, k)
    scores = read(graded(t))
    return (
        read(raw(t))["stop"] == "complete"
        and len(scores["states"]) == 30
        and all(x["upper"] < 0.01 for x in [scores["common"], *scores["states"]])
    )


def repeat(cases, keys):
    pairs = [(c, k) for c in cases for k in keys if passed(c, k)]
    for rep, order in [(2, pairs), (3, reversed(pairs))]:
        for c, k in order:
            if not raw(tag(c, k, rep)).exists():
                launch(c, k, rep)


if __name__ == "__main__":
    repeat(
        CASES if len(sys.argv) < 2 else sys.argv[1].split(","),
        POLICIES if len(sys.argv) < 3 else sys.argv[2].split(","),
    )
