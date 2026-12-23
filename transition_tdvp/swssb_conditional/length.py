"""Finite-ring CMI decay fits versus measured support, holding out each rate."""

from collections import defaultdict
import csv
import json
import numpy as np
from .locality_analysis import records, threshold_predictions
from .locality import OUT


def fit(curve):
    # Exclude the parity-complete window. Its error vanishes algebraically.
    data = curve[:-1]
    r = np.array([x["buffer"] for x in data], float)
    values = np.array([x["one_site_cmi"] for x in data])
    resolved = values > 1e-12
    if resolved.sum() == 0:
        rate, amplitude = 0.0, 0.0
    elif resolved.sum() == 1:
        rate, amplitude = 0.0, values[resolved][0]
    else:
        slope, log_a = np.polyfit(r[resolved], np.log(values[resolved]), 1)
        rate = max(0.0, -slope)
        amplitude = np.exp(np.mean(np.log(values[resolved]) + rate * r[resolved]))
    xi = 1 / rate if rate > 1e-8 else None
    # Profile a nonnegative plateau and amplitude jointly across candidate
    # finite lengths. A constant curve cannot identify the length.
    lengths = np.geomspace(0.05, 1e4, 240)
    kernels = np.exp(-r[None, :] / lengths[:, None])
    centers = kernels - kernels.mean(axis=1, keepdims=True)
    amplitudes = np.maximum(
        0, (centers @ values) / np.maximum(np.sum(centers**2, axis=1), 1e-40)
    )
    offsets = np.maximum(0, values.mean() - amplitudes * kernels.mean(axis=1))
    no_offset = offsets == 0
    amplitudes[no_offset] = (kernels[no_offset] @ values) / np.sum(
        kernels[no_offset] ** 2, axis=1
    )
    residual = values - (offsets[:, None] + amplitudes[:, None] * kernels)
    ix = np.argmin(np.sum(residual**2, axis=1))
    flat = np.ptp(values) < 1e-10
    for x in curve:
        x["ordinary_decay_fit"] = amplitude * np.exp(-rate * x["buffer"])
        x["ordinary_decay_above_plateau"] = (
            0.0 if flat else amplitudes[ix] * np.exp(-x["buffer"] / lengths[ix])
        )
    return dict(
        raw_xi=xi,
        amplitude=amplitude,
        plateau=offsets[ix],
        plateau_xi=None if flat else lengths[ix],
        widths=len(r),
        flat=bool(flat),
    )


def main():
    groups = defaultdict(list)
    keys = ("n", "prep", "alpha", "center", "t", "exposure")
    for f in sorted(OUT.glob("locality_n*.csv.gz")):
        for row in records(f):
            groups[tuple(row[k] for k in keys)].append(row)
    fits = []
    for key, curve in groups.items():
        curve.sort(key=lambda x: x["buffer"])
        fits.append(dict(zip(keys, key), **fit(curve)))
    with (OUT / "ordinary_lengths.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(fits[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(fits)
    curves = list(groups.values())
    results = [
        threshold_predictions(curves, "controlled", metric, tol)
        for tol in (0.01, 0.001, 0.0001)
        for metric in (
            "ordinary_decay_fit",
            "ordinary_decay_above_plateau",
            "one_site_cmi",
            "parity_cmi",
            "collar1_loss",
            "cmi_loss",
        )
    ]
    (OUT / "ordinary_length_prediction.json").write_text(
        json.dumps(
            dict(
                fits=len(fits),
                flat=sum(r["flat"] for r in fits),
                unbounded_raw_length=sum(r["raw_xi"] is None for r in fits),
                validation=results,
            ),
            indent=2,
        )
        + "\n"
    )
    print([(r["metric"], round(r["mae"], 3)) for r in results if r["cutoff"] == 0.001])


if __name__ == "__main__":
    main()
