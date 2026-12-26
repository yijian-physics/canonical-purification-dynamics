"""Descriptive unweighted log-log slopes, not asymptotic exponents."""

import numpy as np


def load(file):
    return np.genfromtxt(file, delimiter=",", names=True)


def analyze(data, key, power):
    n = data["N"]
    k = np.abs(data[key])
    print("N, r, coefficient, scaled coefficient, adjacent doubling exponent")
    for N, r, x, e in zip(n, data["r"], k, np.r_[np.nan, np.diff(np.log2(k))]):
        print("%4d %3d  %14.6f  %10.6f  %7.4f" % (N, r, x, x / N**power, e))
    for cutoff in (32, 64, 128):
        t = n >= cutoff
        if sum(t) < 3:
            continue
        x = np.log(n[t])
        x -= x.mean()
        m = x @ np.log(k[t]) / (x @ x)
        err = np.linalg.norm(x * data[key + "_SE"][t] / k[t]) / (x @ x)
        print("N >= %d log-log fit %.5f, propagated sampling SE %.5f" % (cutoff, m, err))


d = load("zfinal.csv")
for r in [16, 8, 4, 2]:
    print("K4, r/N=1/%d" % r)
    analyze(d[d["N"] == d["r"] * r], "K", 1.75)
print("Absolute K6, r/N=1/8")
s = load("zsix.csv")
analyze(s, "K6", 2.625)
print("N, |coefficient ratio|, ratio of contributions for p=.40, .45, .475")
for row in s:
    a = abs(row["K6"] / row["K"])
    print("%d %.5f %.5f %.5f %.5f" % (row["N"], a, 0.04 * a, 0.01 * a, 0.0025 * a))
