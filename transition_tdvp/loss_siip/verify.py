"""Check archived peaks, endpoint grids, reported counters, and target status."""
import csv
from pathlib import Path
import math

DATA = Path(__file__).with_name("results")


def read(name):
    with (DATA/(name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def verify():
    for source, detail in [("comparison", "endpoints"), ("extended", "extended_endpoints"),
                           ("long", "long_endpoints")]:
        runs, ends = read(source), read(detail)
        key = ["model", "n", "method", "end"]
        key += ["gamma"] if source == "long" else ["start", "prep"]
        total = 0
        for r in runs:
            group = [x for x in ends if all(r[k] == x[k] for k in key)]
            times = [float(x["t"]) for x in group]
            errors = [float(x["error"]) for x in group]
            assert all(math.isfinite(e) and 0 <= e <= 2 for e in errors)
            assert len(times) == int(r["steps"])+1
            assert all(t < u for t,u in zip(times, times[1:]))
            assert times[-1] == float(r["end"])
            assert errors[-1] == float(r["final"])
            assert max(errors) == float(r["peak"])
            assert times[errors.index(max(errors))] == float(r["peak_t"])
            assert int(r["missed"]) <= int(r["forces"])
            if r["method"] == "extended":
                assert max(errors) < .01, r
            total += len(group)
        assert total == len(ends)
        print(source, len(runs), "paths,", total, "endpoints")
    assert len(read("extended")) == 27
    assert sum(r["method"] == "extended" for r in read("long")) == 7
    for r in read("ring_extended"):
        sample = [x for x in read("ring_extended_samples")
                  if x["prep"] == r["prep"] and x["n"] == r["n"]]
        assert len(sample) == int(r["steps"])
        assert max(float(x["siip_estimate"]) for x in sample) == float(r["sampled_peak"])
        assert all(float(x["siip_upper"]) < .01 for x in sample)
    assert len(read("dimer_gates")) == len(read("spin_pair")) == 88
    assert max(float(r["loss"]) for r in read("dimer_gates")) < 1.e-5
    assert float(read("spin_pair")[0]["loss"]) > .15
    assert all(float(r["peak_upper"]) < .01 for r in read("pump_spatial"))


if __name__ == "__main__":
    verify()
