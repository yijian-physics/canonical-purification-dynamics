"""Replay two historical spin trajectories, a failed frozen force and diagonal drift."""

from pathlib import Path
import json
from ..adaptive_stabilized.baseline import cases, replay, frozen, OLD
from ..vacuum_spatial_tdvp.spin_audit import load_connected
from ..vacuum_spatial_tdvp.observers import score
from ..vacuum_spatial_tdvp.spin_native import native_evolve

OUT = Path(__file__).with_name("results") / "spin"


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    table = []
    for arm in ("II", "EII"):
        case = next(
            c
            for c in cases()
            if c.model == "s120" and c.arm == arm and c.maxiter == 100
        )
        r = replay(case)
        table.append(dict(name="historical fixed " + arm, report=r))
    path = OLD / "snapshots" / "s120_II_midpoint_0.0673499.npz"
    table.append(dict(name="historical frozen force", report=frozen(path)))
    old = OUT.parents[2] / "vacuum_spatial_tdvp" / "results" / "spin" / "connected"
    for balanced in (False, True):
        stem = "tn_6_4_1p0_8p0_0p005_0p0001_0p0009765625_3" + (
            "_2_24_0_1" if balanced else ""
        )
        path = old / (stem + ".npz")
        arr = []
        for t in (1 / 256, 0.125, 8.0):
            x = load_connected(path, t)
            arr.append(dict(t=t, error=score("s120", t, x, basis="x")["signed_actual"]))
        table.append(dict(name="archived native N6 " + str(balanced), report=arr))
    states, rows = native_evolve(4, 4, 1.0, 0.125, order=3, rk=2)
    table.append(
        dict(
            name="rerun native N4",
            report=[
                dict(t=t, error=score("s120", t, x, basis="x")["signed_actual"])
                for t, x in states.items()
            ],
        )
    )
    (OUT / "baseline.json").write_text(
        json.dumps(table, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
