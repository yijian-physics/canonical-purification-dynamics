"""Stable late-time, finite-time and finite-size checks for endpoint CMI."""

import csv
import math

import numpy as np

from .reference import F, GAMMA, TC, dimer_data, root_mpo
from .transition_decay import decay


def scaling():
    for t in (0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 30.0, 40.0, 50.0):
        q, loss, logq, xi = dimer_data(t)
        yield dict(
            t=t,
            Q=q,
            deficit=loss,
            xi=xi,
            leading=2 * np.exp(4 * GAMMA * t),
            ratio=0.5 * xi * np.exp(-4 * GAMMA * t),
        )


def correlation():
    for m in [2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2**16, 2**24, 2**32, 2**40]:
        n = 2 * m + 1
        t = math.log(m) / (4 * GAMMA)
        q, loss, logq, xi = dimer_data(t)
        predicted = math.exp(m * logq)
        direct, discrepancy, norm_error, peak_bond = ("",) * 4
        if m <= 1024:
            x = root_mpo(n, t)
            direct = x.product_expectation({0: F, n - 1: F}).real
            discrepancy = abs(direct - predicted)
            norm_error = abs(x.norm() - 1.0)
            peak_bond = x.bond_dimension()
            assert discrepancy < 1.0e-9 and norm_error < 1.0e-9
        yield dict(
            n=n,
            m=m,
            t=t,
            deficit=loss,
            C=predicted,
            target=np.exp(-1),
            direct=direct,
            norm_error=norm_error,
            peak_bond=peak_bond,
            discrepancy=discrepancy,
        )


def divergence():
    for sign in [-1, 1]:
        for k in range(5, 61):
            delta = 10.0 ** (-k / 10)
            t = TC + sign * delta
            q, loss, logq, xi = dimer_data(t, True)
            yield dict(
                time=t, side=sign, offset=delta, deficit=loss, xi=xi, compensated=xi * delta**2
            )


def fits(rows):
    for sign in [-1, 1]:
        for k in range(1, 5):
            lo, hi = 10.0 ** (-k - 2), 10.0 ** (-k)
            sub = [r for r in rows if r["side"] == sign and lo <= r["offset"] <= hi]
            x = np.log([r["offset"] for r in sub])
            y = np.log([r["xi"] for r in sub])
            slope, intercept = np.polyfit(x, y, 1)
            yield dict(
                side=sign,
                lo=lo,
                hi=hi,
                count=len(x),
                power=-slope,
                prefactor=np.exp(intercept),
                max_log_residual=max(abs(y - intercept - slope * x)),
            )


def rates(points):
    out = {}
    for r in points:
        k = (float(r["V"]), int(r["bath"]), float(r["time"]))
        out.setdefault(k, {})[int(r["n"])] = float(r["cmi"])
    for (v, b, t), d in out.items():
        if len(d) < 3 or min(d.values()) < 1.0e-11:
            continue
        lo = 0.5 * math.log(d[5] / d[7])
        hi = 0.5 * math.log(d[7] / d[9])
        yield dict(
            V=v,
            bath=b,
            time=t,
            slope57=lo,
            slope79=hi,
            slope59=(lo + hi) / 2,
            spread=abs(hi - lo),
            predicted=-0.5 * dimer_data(t, b)[2] if not v else "",
        )


def asymptotics(save, path):
    save("late", scaling())
    save("corrN", correlation())
    data = list(divergence())
    save("length", data)
    save("fits", fits(data))
    with (path / "points.csv").open() as f:
        save("rates", rates(csv.DictReader(f)))
    save("decay", decay())
