"""Measure same-bond reference capacity at each recorded pump path's worst endpoint."""

import gzip
import json
from pathlib import Path

from factor_tdvp.tangent_solver import tn
from ..pump_scaling.representation import independent_root


def main():
    directory = Path(__file__).parent / "results"
    rows = []
    for path in sorted(directory.glob("pump_*.json.gz")):
        with gzip.open(path, "rt") as stream:
            data = json.load(stream)
        summary = data["summary"]
        accepted = [r for r in data["rows"] if r["accepted"]]
        worst = max(accepted, key=lambda r: r["score"]["upper"])
        assert worst["score"]["upper"] == summary["upper"]
        bond = worst["bond"]
        ref, info = independent_root(
            summary["sites"], worst["t"], data["adapter"]["gamma"], bond
        )
        rows.append(
            dict(
                tag=summary["tag"],
                sites=summary["sites"],
                t=worst["t"],
                bond=bond,
                evolved_lower=worst["score"]["lower"],
                evolved_upper=worst["score"]["upper"],
                single_cut_floor=info["cut_lower"],
                constructed_normalized_upper=info["signed_export_upper"]
                + abs(tn.norm(ref) - 1.0),
            )
        )
    (directory / "pump_capacity.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Scored {len(rows)} worst accepted endpoints")


if __name__ == "__main__":
    main()
