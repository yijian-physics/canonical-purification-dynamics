"""Compare regenerated trajectories and archived runs after auditing both individually."""

import argparse
from pathlib import Path
from .run import HERE, read, schedule


def compare(folder):
    gaps = []
    exact = 0
    for job in schedule():
        name = "logs/" + job["name"] + ".json"
        x, y = read(HERE / name), read(folder / name)
        assert x["common"]["hash"] == y["common"]["hash"]
        for k in ["completed", "passed", "first_failure"]:
            assert x[k] == y[k]
        for a, b in zip(x["calls"], y["calls"]):
            assert (a["j"], a["backend"]) == (b["j"], b["backend"])
            assert a["check"]["bonds"] == b["check"]["bonds"]
            gaps.append(abs(a["check"]["raw"] - b["check"]["raw"]))
            exact += int(a["output"] == b["output"])
    print(
        len(gaps),
        "output checks,",
        exact,
        "identical hashes. Maximum signed-distance change",
        max(gaps),
    )
    assert max(gaps) < 1e-8 and len(gaps) == 128


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
