"""Direct paired-mesh audit on completed pump trajectories and their archived roots."""

import csv
import gzip
import hashlib
import json
from itertools import zip_longest

import numpy as np
from factor_tdvp.tangent_solver import tn

from .pump import Settings
from .pump_runs import OUT


def read_root(data, times, t, n):
    index = times.index(t)
    state = tn.MPS(n)
    state.tensors = [data[f"x{index}_{j}"] for j in range(n)]
    state.center = n - 1
    state.max_bond = state.bond_dimension()
    return state


def family(settings):
    raw = vars(Settings(**settings)).copy()
    for key in ("group", "mesh", "budget", "repeat"):
        raw.pop(key)
    return raw


def paired_cases(records, arm, n, stop, coarse, fine, group_families):
    pair = []
    for width, groups in ((coarse, group_families[0]), (fine, group_families[1])):
        cases = [
            (path, d)
            for path, d in records
            if d["summary"]["completed"]
            and d["summary"]["group"] in groups
            and d["settings"]["arm"] == arm
            and d["settings"]["n"] == n
            and d["settings"]["stop"] == stop
            and d["settings"]["mesh"] == width
        ]
        if len(cases) != 1:
            raise ValueError(
                f"Expected one completed case at {arm},{n},{stop},{width}: {len(cases)}"
            )
        pair.append(cases[0])
    (p, a), (q, b) = pair
    settings = family(a["settings"])
    if settings != family(b["settings"]):
        raise ValueError("Paired numerical settings differ beyond their mesh")
    ca, cb = ([r["t"] for r in journal["journal"]] for journal in (a, b))
    if ca == cb or coarse < 1.3 * fine:
        raise ValueError(
            "Paired accepted clocks or nominal meshes are indistinguishable"
        )
    mismatch = next(i for i, (l, r) in enumerate(zip_longest(ca, cb)) if l != r)
    ta = p.with_name(a["summary"]["case"] + ".npz")
    tb = q.with_name(b["summary"]["case"] + ".npz")
    with np.load(ta) as za, np.load(tb) as zb:
        grid_a, grid_b = za["times"].tolist(), zb["times"].tolist()
        distances = {
            t: tn.distance(read_root(za, grid_a, t, n), read_root(zb, grid_b, t, n))
            for t in sorted(set(grid_a) & set(grid_b))
        }
    return dict(
        arm=arm,
        n=n,
        stop=stop,
        cap=settings["cap"],
        work=settings["work"],
        method_chart=settings["chart"],
        coarse_case=a["summary"]["case"],
        fine_case=b["summary"]["case"],
        coarse_mesh=coarse,
        fine_mesh=fine,
        ratio=coarse / fine,
        coarse_steps=a["summary"]["steps"],
        fine_steps=b["summary"]["steps"],
        coarse_peak=a["summary"]["peak_upper"],
        fine_peak=b["summary"]["peak_upper"],
        coarse_endpoint=a["summary"]["endpoint_upper"],
        fine_endpoint=b["summary"]["endpoint_upper"],
        first_different_index=mismatch,
        first_coarse_time=ca[mismatch],
        first_fine_time=cb[mismatch],
        common_archived_roots=len(distances),
        max_paired_distance=max(distances.values()),
        paired_terminal_distance=distances[stop],
        physical_settings_sha256=hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode()
        ).hexdigest(),
    )


def main():
    records = []
    for path in sorted(OUT.glob("*.json.gz")):
        with gzip.open(path, "rt") as file:
            records.append((path, json.load(file)))
    rows = []
    for arm in ("S-PCG", "S-II-P"):
        for n, stop, coarse, fine, groups in (
            (4, 16.0, 0.018, 0.012, (("strictfast",), ("strictfast",))),
            (6, 16.0, 0.055, 0.039, (("continuation",), ("hold",))),
            (6, 36.0, 0.065, 0.045, (("refine",), ("refine",))),
        ):
            rows.append(paired_cases(records, arm, n, stop, coarse, fine, groups))
    with (OUT / "mesh_pairs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
