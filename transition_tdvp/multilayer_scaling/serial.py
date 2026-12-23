"""Repeat short paths sequentially. Report only cost through jointly passing maps."""

from .config import JOBS, OUT, METHODS, read, rawlog
from .grade import path
from .run import launch
from .tables import check, table

CASES = {"r9a": 1, "s11c-5": 5, "g11c-0": 5, "g11d-0": 1}


def measure(execute=True):
    rows = []
    end = 0
    for key, d in CASES.items():
        j = dict(JOBS[key], depth=d, reps=4)
        name = "timing-" + key
        if execute:
            launch(name, j)
        sc = read(path(key))
        for rep in range(1, 5):
            logs = [read(rawlog(name, m, rep)) for m in METHODS]
            for pos, x in enumerate(logs if rep % 2 else reversed(logs), 1):
                assert x["position"] == pos and x["start_ns"] > end
                end = x["end_ns"]
                m = x["method"]
                check(x, j, read(OUT / "inputs" / (j["source"] + ".json")), name, m, rep)
                main = read(rawlog(key, m))
                assert x["stop"] == "complete" and x["entered"] == main["entered"]
                assert all(
                    c["output"] == main["calls"][i]["output"] for i, c in enumerate(x["calls"])
                )
            for i, (a, b) in enumerate(zip(*(d["calls"] for d in logs)), 1):
                if any(sc["rows"][i][m]["point"] != "pass" for m in METHODS):
                    break
                rows.append(
                    dict(
                        run=key,
                        rep=rep,
                        first=logs[0 if rep % 2 else 1]["method"],
                        k=i,
                        lift=a["elapsed"],
                        siip=b["elapsed"],
                        lift_cpu=a["cpu_sum"],
                        siip_cpu=b["cpu_sum"],
                        wall_ratio=b["elapsed"] / a["elapsed"],
                        cpu_ratio=b["cpu_sum"] / a["cpu_sum"],
                    )
                )
    table("serial.csv", rows)


if __name__ == "__main__":
    measure()
