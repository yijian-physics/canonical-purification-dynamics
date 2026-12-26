"""Turn size-resolved contractions into slopes, checks and a figure."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
KEY = ["axis", "series", "cap", "p"]
CENTRAL = ["S", "C0", "XXratio", "G", "Gconn", "cross", "T", "R2", "lower"]


def slopes(rows):
    """Only match the same branch and the same geometry at precisely N/2."""
    cols = KEY + (["kind", "frac"] if "kind" in rows else [])
    prev = rows.copy()
    prev["n"] *= 2
    r = rows.merge(prev, on=cols + ["n"], validate="one_to_one", suffixes=("", "_prev"))
    out = r[cols + ["n", "label"]].copy()
    out["from_n"] = r.n // 2
    is_z = r.axis == "Z"
    if "S" in rows:
        out["c_eff"] = 6 * (r.S - r.S_prev) / np.log(2)
        out["eta_cross"] = np.log2((r.cross_prev / r.cross).where(~is_z))
        out["eta_R2"] = np.log2((r.R2_prev / r.R2).where(is_z))
        # G_N/C_N lies in [lower_N, 1]. Extremize the ratio independently.
        out["eta_min"] = np.log2((r.C0_prev * r.lower_prev) / r.C0)
        out["eta_max"] = np.log2(r.C0_prev / (r.C0 * r.lower))
    out["eta_G"] = np.log2((r.G_prev / r.G).where(is_z))
    out["eta_XX"] = (
        np.log2(r.XX_prev / r.XX)
        if "XX" in r
        else np.log2((r.XXratio_prev * r.C0_prev) / (r.XXratio * r.C0))
    )
    out["eta_clean"] = np.log2(r.C0_prev / r.C0)
    return out.sort_values(cols + ["n"])


def diagnostics(df):
    if df.duplicated(["label"]).any() or df.duplicated(KEY + ["n"]).any():
        raise ValueError("Duplicate run label or size")
    if not np.isfinite(df[["C0", "S", "p", "XXratio", "G", "Gconn", "cross", "odd"]]).all().all():
        raise ValueError("Nonfinite central measurement")
    z = df.loc[df.axis == "Z"]
    if not np.isfinite(z[["T", "lower", "R2"]]).all().all():
        raise ValueError("Missing finite Z comparison")
    if not np.allclose(z.G / z.C0, z["T"], atol=1e-11, rtol=1e-11):
        raise ValueError("Inconsistent normalization of G")
    out = df[["label", "XXratio", "odd"]].copy()
    out["XX_relative_error"] = abs(df.XXratio - 1)
    out["outside_affinity_band"] = (df.axis == "Z") & (
        (df["T"] < df.lower - 1e-9) | (df["T"] > 1 + 1e-9)
    )
    return out


def compare(df, out):
    ref = pd.read_csv(REF / "central.csv")
    merged = df.merge(
        ref,
        how="left",
        on=KEY + ["n", "label"],
        suffixes=("", "_ref"),
        validate="one_to_one",
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError("Unrecognized reference series")
    errors = merged[["label"]].copy()
    for metric in CENTRAL:
        errors[metric] = abs(merged[metric] - merged[metric + "_ref"])
    errors.to_csv(out / "absolute_differences.csv", index=False)
    print("Max |rerun - reference| by observable")
    print(errors[CENTRAL].max().to_string())
    # Report sensitivity to library and truncation changes rather than rounding away a deviation.
    if errors[CENTRAL].max().max() > 1e-6:
        print("WARNING: at least one difference exceeds 1e-6. Inspect absolute_differences.csv.")


def figure(df, rates, mixed, out):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "ising-siip",
        }
    )
    fig, panels = plt.subplots(1, 3, figsize=(11.3, 3.55), layout="constrained")
    ink, blue, teal, gold, red, purple = (
        "#192D42",
        "#2266AE",
        "#098574",
        "#B76B0F",
        "#AE3945",
        "#82458B",
    )
    grid = [
        ("X", "x", 0.25, ink),
        ("Z", "l", 0.10, teal),
        ("Z", "k", 0.25, blue),
        ("Z", "a", 0.40, gold),
        ("Z", "a", 0.45, red),
        ("Z", "a", 0.48, purple),
    ]
    for axis, s, p, color in grid:
        q = rates[(rates.axis == axis) & (rates.series == s) & (rates.p == p)].sort_values("n")
        if q.empty and axis == "Z" and s == "a":
            q = rates[(rates.axis == axis) & (rates.series == "h") & (rates.p == p)].sort_values(
                "n"
            )
        if q.empty:
            continue
        panels[0].plot(q.n, q.c_eff, "o-", color=color, label=f"{axis}  {p:.2f}", ms=5)
        if axis == "Z":
            panels[1].plot(q.n, q.eta_G, "o-", color=color, ms=5)
    for ax, refs, t in zip(
        panels[:2],
        [(1, 0.5), (0.5, 0.25)],
        ["Half-chain entropy slope", "Doubled spin exponent · Z"],
    ):
        for value in refs:
            ax.axhline(value, ls="--", lw=0.9, color="#8896A1", zorder=0)
        ax.set_title(t, loc="left", fontweight="bold", color=ink)
        if len(ax.lines) == 2:
            ax.text(0.5, 0.55, "No matching size pair", transform=ax.transAxes, ha="center")
    if panels[0].get_legend_handles_labels()[0]:
        panels[0].legend(ncols=2, fontsize=8, frameon=False, loc="best")
    panels[0].set_ylabel(r"$c_{\mathrm{eff}}$")
    panels[1].set_ylabel(r"$\eta_{G}$  at  $r=N/8$")
    ax = panels[2]
    ax.set_title("Cross-copy factorization · Z", loc="left", fontweight="bold", color=ink)
    ax.axhline(1, ls="--", lw=0.9, color="#8896A1", label="independent copies")
    if mixed is not None:
        for prefix, marker, c, cap in [("k", "s", blue, 48), ("f", "o", teal, 56)]:
            v = mixed[
                mixed.label.str.startswith(prefix)
                & (mixed.a * 8 == mixed.n)
                & (mixed.b == mixed.a)
            ].sort_values("n")
            if len(v):
                ax.plot(v.n, v.abab, marker + "-", color=c, label=f"cap {cap}", ms=5)
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.55, "No Z quartet at p = 0.25", transform=ax.transAxes, ha="center")
    ax.set_ylabel(r"$R_{ABAB}$  at  $p=0.25$")
    for index, ax in enumerate(panels):
        ax.set_xscale("log", base=2)
        ax.set_xticks([64, 128, 256], ["64", "128", "256"])
        ax.set_xlim(56, 296)
        ax.set_xlabel("N" if index == 2 else "N  (from N/2 to N)")
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(out / "scaling.svg", metadata={"Date": None})
    fig.savefig(out / "scaling.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REF)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    src, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src / "central.csv")
    checks = diagnostics(df)
    checks.to_csv(out / "checks.csv", index=False)
    print(f"{len(df)} roots, {checks.outside_affinity_band.sum()} central Z bound violations")
    rates = slopes(df)
    rates.to_csv(out / "slopes.csv", index=False)
    print(
        rates[["label", "from_n", "n", "c_eff", "eta_cross", "eta_G", "eta_R2"]]
        .round(6)
        .to_string(index=False)
    )
    geo = pd.read_csv(src / "geometry.csv").merge(
        df[["label"] + KEY], on="label", validate="many_to_one"
    )
    slopes(geo).to_csv(out / "geometry_slopes.csv", index=False)
    mixed = None
    if (src / "z_four.csv").exists():
        mixed = pd.read_csv(src / "z_four.csv")
        pick = mixed.loc[(mixed.a * 8 == mixed.n) & (mixed.b == mixed.a)]
        pick.to_csv(out / "factorization.csv", index=False)
    if (src / "x_ope.csv").exists():
        ope = pd.read_csv(src / "x_ope.csv")
        ope.groupby(["label", "n", "r", "O"])[["ratio", "ref"]].mean().to_csv(
            out / "ope_mean.csv"
        )
        wick = pd.read_csv(src / "xwick.csv")
        wick["wick_error"] = abs(wick.ratio - wick.wick)
        wick["clean_error"] = abs(wick.ratio - wick.ref)
        wick.groupby(["root", "n"])[["wick_error", "clean_error"]].max().to_csv(
            out / "wick_max.csv"
        )
        strings = pd.read_csv(src / "xstrings.csv")
        s = strings[(strings.r * 8 == strings.n) & (strings.i > 0)].copy()
        s["series"] = s.root.str[0]
        s["F"] = (s.M + s.U) / 2
        s["F0"] = (s.M0 + s.U0) / 2
        s.to_csv(out / "strings.csv", index=False)
        paired = s.merge(s.assign(n=s.n * 4), on=["series", "n"], suffixes=("", "_small"))
        exps = paired[["series", "n"]].copy()
        for key in ("D", "D0", "F", "F0"):
            exps[key] = 0.5 * np.log2(paired[key + "_small"] / paired[key])
        exps.to_csv(out / "string_exponents.csv", index=False)
    if args.compare:
        compare(df, out)
    figure(df, rates, mixed, out)


if __name__ == "__main__":
    main()
