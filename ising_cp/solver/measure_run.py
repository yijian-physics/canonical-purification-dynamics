"""Measure only named terminal states. Never substitute an archived correlation."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def plan(n, cases):
    if "x" in cases and n >= 64:
        for prefix, suffix, cap in (("x", "_4", 32), ("a", "_s2", 32), ("u", "_s2", 24)):
            yield f"{prefix}{n}{suffix}", "X", 0.25, cap, prefix
    if "weak" in cases and n in (64, 128):
        yield f"l{n}_4", "Z", 0.10, 48, "l"
    if "mid" in cases:
        yield f"k{n}_4", "Z", 0.25, 48, "k"
        if n >= 64:
            yield f"f{n}_3", "Z", 0.25, 56, "f"
    for case, cap, prefix in (("strong", 48, "a"), ("control", 32, "h")):
        if case in cases:
            for pc in (40, 45, 48):
                yield f"{prefix}{pc}n{n}b{cap}", "Z", pc / 100, cap, prefix


def main(roots):
    os.environ["ROOTS"] = str(roots)
    from core import load
    from mirror import project
    from entropy import entropy
    from ope import fields, A, B, P, gather, g
    from finite import allcorr, bnd
    from renyi2 import mps, calc
    import xstrings, xwick

    spec = json.loads(Path("run.json").read_text())
    data, geometry, four, ope, xfour = [], [], [], [], []
    xsizes = []
    for n in spec["sizes"]:
        r = n // 8
        i = (n - r) // 2
        j = i + r
        C, A2, S, H = allcorr(n, i, j)
        psi = mps(n)
        if "x" in spec["cases"] and n >= 64:
            xsizes.append(n)
        r2 = {}
        for label, axis, p, cap, series in plan(n, spec["cases"]):
            print("Contracting", label, flush=True)
            y, odd = project(load(label))
            if len(y) != n:
                raise ValueError(f"Wrong length for {label}")
            op = fields(y)
            is_z = axis == "Z"
            xx = op({i: A, j: A})
            G = op({i: P, j: P})
            if is_z and p not in r2:
                r2[p] = calc(psi, p)
            row = dict(
                label=label,
                axis=axis,
                series=series,
                n=n,
                p=p,
                cap=cap,
                S=entropy(y),
                odd=odd,
                C0=C,
                XXratio=xx / (C * ((1 - 2 * p) ** 2 if is_z else 1)),
                G=G,
                Gconn=G - op({i: P}) * op({j: P}),
                cross=op({i: A, j: B}),
                T=G / C if is_z else None,
                R2=r2.get(p) if is_z else None,
                lower=(bnd(n, p, C, A2, S, H)["lower"] if p >= 0.4 else C) if is_z else None,
            )
            data.append(row)
            for d in [n // 16, n // 8, n // 4]:
                start = (n - d) // 2
                v = g(n)
                pairs = []
                for h in range(start - n // 16, start + n // 16):
                    pairs.append(
                        (
                            op({h: P, h + d: P}),
                            op({h: A, h + d: A}),
                            np.linalg.det(-v[h + 1 : h + d + 1, h : h + d]),
                        )
                    )
                for kind, values in (
                    ("center", pairs[n // 16]),
                    ("mean", np.mean(pairs, axis=0)),
                ):
                    geometry.append(
                        dict(
                            label=label,
                            n=n,
                            frac=d / n,
                            kind=kind,
                            G=values[0],
                            XX=values[1],
                            C0=values[2],
                        )
                    )
            if axis == "X":
                short, mixed = gather(label, n, roots)
                ope.extend(short)
                xfour.extend(mixed)
            elif n >= 64 and series in ("k", "f"):
                for a, b in [
                    (n // 16, n // 16),
                    (n // 8, n // 8),
                    (n // 16, n // 8),
                    (n // 8, n // 16),
                    (n // 16, n // 32),
                    (n // 8, n // 4),
                    (n // 32, n // 32),
                ]:
                    h = (n - 2 * a - b) // 2
                    m, k, l = h + a, h + a + b, h + 2 * a + b
                    detail = dict(label=label, n=n, a=a, b=b, x=(a / (a + b)) ** 2)
                    for word, (s, t, u, w) in zip(
                        ("aabb", "abab", "abba"), ((h, m, k, l), (h, k, m, l), (h, l, m, k))
                    ):
                        den = op({s: A, t: A}) * op({u: B, w: B})
                        detail[word] = op({s: A, t: A, u: B, w: B}) / den
                        clean = np.linalg.det(-v[s + 1 : t + 1, s:t]) * np.linalg.det(
                            -v[u + 1 : w + 1, u:w]
                        )
                        detail["physical_" + word] = den / (clean * (1 - 2 * p) ** 4)
                    four.append(detail)
    for filename, records in (
        ("central", data),
        ("geometry", geometry),
        ("z_four", four),
        ("x_ope", ope),
        ("x_mixed", xfour),
    ):
        if records:
            frame = pd.DataFrame(records)
            if filename == "x_ope":
                # Retain every midpoint used in the comparison and offset average.
                frame = frame[(frame.frac == 0.5) & frame.r.isin([8, 16, 32])]
            frame.to_csv(filename + ".csv", index=False, float_format="%.14g")
    if xsizes:
        xstrings.measure(sizes=xsizes)
        xwick.run(sizes=xsizes)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
