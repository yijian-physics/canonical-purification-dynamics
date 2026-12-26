"""Compare all pre-fit observables in one production run against the reference set."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "solver"))
from measure_run import plan

FILES = {
    "central": "label",
    "geometry": "label n frac kind",
    "z_four": "label n a b",
    "x_ope": "label n r offset frac O",
    "x_mixed": "label n a b",
    "xes": "root n idx",
    "xrenyi": "root n alpha",
    "xstrings": "root n i j",
    "xfour": "root n i j k l",
    "xwick": "root n i j k l",
}


def compare(folder, atol):
    cfg = json.loads((folder / "run.json").read_text())
    labels = {row[0] for n in cfg["sizes"] for row in plan(n, cfg["cases"])}
    names = labels.copy()
    if "x" in cfg["cases"]:
        names.update(f"Ising{n}" for n in cfg["sizes"] if n >= 64)
    failures = []
    for stem, keys in FILES.items():
        name = stem + ".csv"
        ref = pd.read_csv(PACKAGE / "reference" / name)
        key = keys.split()
        ref = ref[ref[key[0]].isin(names if key[0] == "root" else labels)]
        if ref.empty:
            continue
        ref = ref.set_index(key, verify_integrity=True).sort_index()
        cur = pd.read_csv(folder / name).set_index(key, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(ref.index, cur.index)
        pd.testing.assert_index_equal(ref.columns, cur.columns)
        numeric = list(ref.select_dtypes(include="number"))
        pd.testing.assert_frame_equal(ref.drop(columns=numeric), cur.drop(columns=numeric))
        x, y = ref[numeric].to_numpy(), cur[numeric].to_numpy()
        largest = np.nanmax(abs(x - y))
        print(f"{name:18} {len(ref):4} rows   max absolute difference {largest:.4g}")
        if not np.allclose(x, y, atol=atol, rtol=0, equal_nan=True):
            failures.append(name)
    if failures:
        raise SystemExit(
            "Check tables outside the requested numerical tolerance: " + ", ".join(failures)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    compare(args.folder, args.atol)
