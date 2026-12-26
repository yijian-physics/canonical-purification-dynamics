"""Regression tests on archived contractions and independent analytic bounds."""

from pathlib import Path
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze import REF, diagnostics, slopes

sys.path.insert(0, str(ROOT / "solver"))
from finite import allcorr, bnd
from measure_run import plan
from run import SIZES, CASES


def check():
    df = pd.read_csv(REF / "central.csv")
    expected = {label for n in SIZES for label, *_ in plan(n, CASES)}
    if set(df.label) != expected or len(df) != 42:
        raise ValueError("Wrong set of production states")
    if diagnostics(df).outside_affinity_band.any():
        raise ValueError("A reference state violates a central bound")
    geo = pd.read_csv(REF / "geometry.csv")
    lookup = geo[(geo.frac == 0.125) & (geo.kind == "center")].set_index("label")
    np.testing.assert_allclose(df.G, lookup.loc[df.label, "G"], rtol=1e-11)
    rates = slopes(df).set_index("label")
    # Regression values at published precision. No solver uses these values.
    for label, c, eta in [
        ("x256_4", 0.500116, 0.249110),
        ("l128_4", 1.055538, 0.495752),
        ("k256_4", 1.057182, 0.502289),
        ("f256_3", 1.063618, 0.496676),
        ("a48n256b48", 0.530612, 0.250645),
    ]:
        row = rates.loc[label]
        np.testing.assert_allclose(
            [row.c_eff, row.eta_G if row.axis == "Z" else row.eta_cross],
            [c, eta],
            rtol=0,
            atol=1e-6,
        )
    for n in SIZES:
        r = n // 8
        i = (n - r) // 2
        terms = allcorr(n, i, i + r)
        for p in (0.4, 0.45, 0.48):
            lower = bnd(n, p, *terms)["lower"]
            subset = df[(df.axis == "Z") & (df.n == n) & (df.p == p)]
            np.testing.assert_allclose(subset.lower, lower, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        rates.loc["a48n256b48", ["eta_min", "eta_max"]].to_numpy(float),
        [0.245351, 0.268041],
        rtol=0,
        atol=1e-6,
    )
    z = pd.read_csv(REF / "z_four.csv")
    v = z[(z.a * 8 == z.n) & (z.b == z.a) & z.label.str.startswith("f")].sort_values("n")
    np.testing.assert_allclose(v.abab, [1.273543, 1.230928, 1.163358], atol=1e-6, rtol=0)
    x = pd.read_csv(REF / "x_ope.csv")
    v = x[(x.label == "x256_4") & (x.O == "QZ")].groupby("r").ratio.mean()
    np.testing.assert_allclose(v, [-0.492852, -0.532373, -0.599677], atol=1e-6, rtol=0)
    print(
        f"Checked {len(df)} roots, {len(rates)} matched size pairs, X OPE, Z four-point ratios and finite-chain bounds."
    )


if __name__ == "__main__":
    check()
