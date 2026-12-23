"""Check archived costs, inputs, signed bounds and selection bookkeeping."""

import json
import math

from .probe import HERE, KEYS, MODES, dr


def audit():
    if not __debug__:
        raise RuntimeError("enable assertions")
    bank = json.loads(dr.INDEX.read_text())
    for key in KEYS:
        rows = {}
        for mode in MODES:
            r = json.loads((HERE / f"{key}-{mode}.json").read_text())
            rows[mode] = r
            assert (key, mode) == (r["key"], r["mode"])
            assert 0 < r["wall"] <= 180 and 0 < r["observer"] < 600
            assert 0 < r["rss"] <= r["worker_rss"] < 2048
            assert 0 < r["solve"] + r["select"] < r["wall"]
            assert not r["first"]["orbit_allowed"] and r["first"]["status"] == "complete"
            assert r["before"]["digest"] == bank[key]["hash"]
            assert r["after"]["p"] == bank[key]["p"] and r["after"]["j"] == bank[key]["j"]
            assert max(r["middle"]) <= (76 if mode == "uniform" else 36)
            assert max(r["after"]["bonds"]) <= (36 if mode == "limited" else 76)
            for label in ("before", "after"):
                z = r[label]
                assert z["herm"] < 1.0e-9 and z["radius"] == 0
                assert abs(z["upper"] - z["raw"] - dr.GUARD) < 1.0e-14
            assert r["before"]["upper"] < 0.01
            assert abs(math.sqrt(sum(x * x for x in r["cuts"])) - r["missing"]) < 1.0e-12
            if mode == "select":
                assert 0 < r["dropped"] < r["missing"]
                assert all(i + j <= 76 for i, j in zip(r["counts"], r["middle"]))
            else:
                assert r["dropped"] == 0 and not r["counts"]
            print(key, mode, r["after"]["upper"], r["wall"])
        for mode in ("limited", "select"):
            assert rows[mode]["middle"] == rows["expanded"]["middle"]
            assert abs(rows[mode]["norm"] - rows["expanded"]["norm"]) < 1.0e-10
        assert rows["select"]["after"]["bonds"] == rows["expanded"]["after"]["bonds"]


if __name__ == "__main__":
    audit()
