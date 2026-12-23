"""Apply the identical offline experiment to the existing seed-only ablation."""

import csv, sys
from . import restarts as r
from .design import OUT, JOBS, read, raw, scored
from .economy import origin, METHOD, OPTS


def records(name):
    with (OUT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def run():
    r.initialize()
    rows = []
    old = records("restart.csv")
    for k in r.CASES:
        label = origin(k, JOBS[k])
        if label == k:
            points = [x for x in old if x["key"] == k and x["method"] == METHOD]
        else:
            r.run_case(k, [METHOD], source=label, options=OPTS)
            points = read(r.out_path(label, METHOD))
        rows.extend(dict(row, method="seed", source=label) for row in points)
    r.table(OUT / "seed_restart.csv", rows)


def verify():
    prior = {(a["key"], int(a["k"])): a for a in records("restart.csv") if a["method"] == METHOD}
    extra = records("seed_restart.csv")
    assert len(extra) == len(prior) == 45
    for a in extra:
        i, k = int(a["event"]), a["source"]
        b = prior.pop((a["key"], int(a["k"])))
        assert a["input_hash"] == b["input_hash"]
        assert a["production_hash"] == read(raw(k, METHOD))["calls"][i - 1]["output"]
        assert abs(float(a["propagated"]) - read(scored(k))["rows"][i][METHOD]["raw"]) < 2e-7
        x, f, d, c = map(float, [a["propagated"], a["fresh"], a["difference"], a["cross_term"]])
        assert abs(x * x - f * f - d * d - c) < 1e-10
    print("Verified 45 predictor-only decompositions")


if __name__ == "__main__":
    if "--run" in sys.argv:
        run()
    verify()
