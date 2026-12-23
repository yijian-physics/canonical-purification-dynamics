"""Supplementary diagnostic after saturation. Keep the primary tests and policies fixed."""

import sys
from .design import JOBS, scored, read
from .run import launch
from .grade import grade
from .ablate import TESTS
from .tables import write, rows

KEYS = ["low11d-1", "low11d-0", "g11d-0", "shuffle9d", "s9d-5", "g65c-1"]


def main(execute):
    m, opts = TESTS["seed"]
    out, traces, stops = [], [], []
    for k in KEYS:
        j = JOBS[k]
        label = "resource-" + k
        if execute:
            launch(label, j, m, opts)
            grade(label, j, [m])
        ev, summary, status = rows(label, j, m, opts, read(scored(label)), "seed")
        out.append(dict(summary, parent=k))
        traces.extend(ev)
        stops.append(status)
    write("resource.csv", out)
    write("resource_events.csv", traces)
    write("resource_completion.csv", stops)


if __name__ == "__main__":
    main("--run" in sys.argv)
