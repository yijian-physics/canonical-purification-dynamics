"""Observer-only physical state and root velocity ranks on matched A clocks."""

from pathlib import Path
import argparse
import numpy as np
from ...dynamical_markov.model import TIMES
from ...scaling_adaptive_siip.cross_static import derivative, normalized_tt_error
from ...scaling_adaptive_siip import prefix
from ...adaptive_spatial_siip.crossing import save

DATA = Path(__file__).with_name("data")
CAPS = (
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    10,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    56,
    64,
    72,
    80,
    96,
    128,
    160,
    192,
    256,
)
SIZES = (5, 7, 9)


def retained(n):
    rows = prefix.read(
        prefix.HERE / "cross_candidate" / f"primary_candidate_{n}_0.5_0" / "steps.csv.gz"
    )
    return {float(r["t"]): r for r in rows if r["phase"] == "A"}


def inspect(n, t, actual):
    y, v, res = derivative(n, t)
    speed = np.linalg.norm(v)
    v /= speed
    detail = []
    for cut in range(1, n):
        state = np.linalg.svd(y.reshape(4**cut, -1), compute_uv=False)
        vel = np.linalg.svd(v.reshape(4**cut, -1), compute_uv=False)
        detail.append(
            dict(
                n=n,
                t=t,
                cut=cut,
                retained=int(actual["ranks"].split()[cut - 1]),
                state_min=np.count_nonzero(
                    np.cumsum(state[::-1] ** 2) >= (0.01 - prefix.GUARD) ** 2
                ),
                velocity_min=np.count_nonzero(np.cumsum(vel[::-1] ** 2) >= 0.01**2),
            )
        )
        for cap in CAPS:
            detail[-1][f"state{cap}"] = np.linalg.norm(state[cap:])
            detail[-1][f"velocity{cap}"] = np.linalg.norm(vel[cap:])
    rows = []
    for cap in CAPS:
        if cap > 4 ** (n // 2):
            break
        rows.append(
            dict(
                n=n,
                t=t,
                cap=cap,
                state_lower=max(d[f"state{cap}"] for d in detail),
                velocity_lower=max(d[f"velocity{cap}"] for d in detail),
                state_tt=normalized_tt_error(y, cap),
                velocity_tt=normalized_tt_error(v, cap),
            )
        )
        if (
            cap >= 40
            and rows[-1]["velocity_tt"] < 0.01
            and rows[-1]["state_tt"] < 0.01 - prefix.GUARD
        ):
            break
    summary = dict(
        n=n,
        t=t,
        speed=speed,
        sylvester_residual=res,
        state_necessary=max(d["state_min"] for d in detail),
        state_tested=min(r["cap"] for r in rows if r["state_tt"] + prefix.GUARD < 0.01),
        velocity_necessary=max(d["velocity_min"] for d in detail),
        velocity_tested=min(r["cap"] for r in rows if r["velocity_tt"] < 0.01),
        retained=int(actual["bond"]),
        solver_raw=float(actual["error"]),
    )
    return detail, rows, summary


def run():
    cuts, grid, summary = [], [], []
    for n in SIZES:
        baseline = retained(n)
        for t in TIMES:
            c, r, s = inspect(n, t, baseline[t])
            cuts += c
            grid += r
            summary.append(s)
            print(s, flush=True)
    save(DATA / "cuts.csv.gz", cuts)
    save(DATA / "grid.csv", grid)
    save(DATA / "ranks.csv", summary)


def audit():
    g = prefix.read(DATA / "grid.csv")
    c = prefix.read(DATA / "cuts.csv.gz")
    summary = prefix.read(DATA / "ranks.csv")
    assert [(int(r["n"]), float(r["t"])) for r in summary] == [(n, t) for n in SIZES for t in TIMES]
    total_c = 0
    total_g = 0
    for row in summary:
        n, t = int(row["n"]), float(row["t"])
        old = retained(n)[t]
        cuts = [r for r in c if r["n"] == str(n) and float(r["t"]) == t]
        grid = [r for r in g if r["n"] == str(n) and float(r["t"]) == t]
        total_g += len(grid)
        total_c += len(cuts)
        assert [int(r["cut"]) for r in cuts] == list(range(1, n))
        assert [int(r["cap"]) for r in grid] == list(CAPS[: len(grid)])
        assert abs(float(old["error"]) - float(row["solver_raw"])) < 1.0e-14
        assert 0 <= float(row["sylvester_residual"]) < 1.0e-6
        assert [int(r["retained"]) for r in cuts] == list(map(int, old["ranks"].split()))
        assert int(row["retained"]) == int(old["bond"])
        for name, guard in [("state", prefix.GUARD), ("velocity", 0.0)]:
            necessary = max(int(x[name + "_min"]) for x in cuts)
            assert necessary == int(row[name + "_necessary"])
            passing = min(int(r["cap"]) for r in grid if float(r[name + "_tt"]) + guard < 0.01)
            assert passing == int(row[name + "_tested"]) >= necessary
            for r in grid:
                tail = max(float(x[name + r["cap"]]) for x in cuts)
                assert (
                    tail == float(r[name + "_lower"]) and tail <= float(r[name + "_tt"]) + 1.0e-11
                )
                assert (tail + guard < 0.01) == (int(r["cap"]) >= necessary)
    assert len(g) == total_g and len(c) == total_c
    print(len(summary), "matched state/velocity clocks", len(c), "cuts", len(g), "TT caps")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    if p.parse_args().run:
        run()
    audit()
