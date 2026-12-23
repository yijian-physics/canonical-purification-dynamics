"""Regrade matched signed distances, check independent observers, audit tables."""

import argparse
from time import perf_counter
import numpy as np
from . import basis, coupled, short, schmidt, MATCH, chain_distance, target, dense_density, prefix
from ...adaptive_spatial_siip.crossing import save, rss
from ...adaptive_spatial_siip.crossing_reference import matrix, physical_prefix, strang
from ...dynamical_markov.reference import physical

DATA = schmidt.DATA
ORIGINAL = prefix.HERE.parent / "adaptive_spatial_siip" / "rank_data" / "matched.csv"
CONTROL = (MATCH, 0.04, 0.1, 0.2, np.log(2.0), 1.2)
CHECK = (0.045, 0.05, 0.075, 0.1, 0.15, 0.2)


def historical():
    """Before reusing a raw score, verify equality of both split MPOs."""
    split = {}
    for r in prefix.read(ORIGINAL):
        t = float(r["t"])
        if t not in split:
            old, d = strang(17, 0.5, t)
            gap = chain_distance(old, prefix.reference(17, t))
            assert gap < 1.0e-11
            split[t] = (d, gap)
        d, gap = split[t]
        assert abs(float(r["radius"]) - d) < 1.0e-11
        err = float(r["error"])
        radius = prefix.radius(17, t)
        upper = err + radius + prefix.GUARD
        yield dict(
            t=t,
            cap=r["cap"],
            bond=r["bond"],
            raw=err,
            radius=radius,
            guard=prefix.GUARD,
            upper=upper,
            passed=upper < 0.01,
            split_gap=gap,
            archived_s=r["elapsed_s"],
        )


def small():
    """Dense Taylor, blocked square, and independent physical sparse exponentials."""
    for n in (5, 7, 9):
        m = n // 2
        for t in CONTROL:
            y, eps = dense_density(m, t)
            observed = matrix(basis.to_physical(y, tol=1.0e-13))
            density = np.linalg.norm(observed - physical(n, 0.5, t))
            if t <= 0.2:
                ref, aux = coupled.certify(m, t)
                e = np.linalg.norm(matrix(basis.embed(ref)) - physical_prefix(n, 0.5, t))
                assert e < aux["radius"] + prefix.GUARD
            for done in range(m + 1):
                root = physical_prefix(n, 0.5, t, done - 1, finish=True)
                x, r = target(n, t, done)
                gap = np.linalg.norm(matrix(x) - root)
                record = dict(n=n, t=t, done=done, density=density, tail=eps, raw=gap, radius=r)
                if t <= 0.04:
                    record["split"] = np.linalg.norm(matrix(prefix.reference(n, t, done)) - root)
                    record["trajectory"] = short.radius(n, t)
                if t <= 0.2 and done == 0:
                    record.update(coupled=e, coupled_radius=aux["radius"])
                yield record


def refinement():
    """Compare consecutive TT polynomial resolutions on the same coupled dynamics."""
    for t in CHECK:
        start = perf_counter()
        prev = None
        for label, budget, tol in (
            ("loose", 1.0e-7, 1.0e-10),
            ("main", 1.0e-11, 1.0e-13),
            ("tight", 1.0e-13, 1.0e-14),
        ):
            y, info = coupled.taylor(8, t, budget=budget, tol=tol)
            row = dict(t=t, label=label, budget=budget, tol=tol, **info)
            if prev is not None:
                row["difference"] = chain_distance(prev, y)
            if label == "main":
                z = coupled.fit(8, t, 0.5, 1.0e-8, 1.0e-10)
                w = coupled.fit(8, t, 0.25, 1.0e-5, 1.0e-6)
                resid = chain_distance(y, coupled.square(z))
                sign = chain_distance(z, coupled.square(w))
                radius = (
                    np.sqrt(256 * (resid + info["tail"] + info["rounding"]))
                    + (1 + np.sqrt(2)) * sign
                )
                row.update(residual=resid, sign=sign, radius=radius)
            row.update(elapsed=perf_counter() - start, rss=rss())
            print(row, flush=True)
            yield row
            prev = y


def observations():
    save(DATA / "archived.csv", list(historical()))
    save(DATA / "small.csv", list(small()))
    save(DATA / "taylor.csv", list(refinement()))


def audit():
    rows = prefix.read(DATA / "archived.csv")
    expected = list(historical())
    assert len(rows) == len(expected)
    for row, ref in zip(rows, expected):
        for k, x in ref.items():
            if k == "split_gap":
                assert 0 <= float(row[k]) < 1.0e-11
            else:
                assert row[k] == str(x)
        if ref["t"] == MATCH:
            print("Archived", row["cap"], row["upper"])
    controls = prefix.read(DATA / "small.csv")
    assert [(int(r["n"]), float(r["t"]), int(r["done"])) for r in controls] == [
        (n, t, j) for n in (5, 7, 9) for t in CONTROL for j in range(n // 2 + 1)
    ]
    for r in controls:
        n, t, j = int(r["n"]), float(r["t"]), int(r["done"])
        assert 0 <= float(r["density"]) < 1.0e-11 and 0 <= float(r["tail"]) < 2.0e-15
        assert 0 <= float(r["raw"]) < float(r["radius"]) + prefix.GUARD < 1.0e-5
        if t <= 0.04:
            assert float(r["trajectory"]) == short.radius(n, t)
            assert 0 <= float(r["split"]) < short.radius(n, t) + prefix.GUARD
        if t <= 0.2 and not j:
            assert 0 <= float(r["coupled"]) < float(r["coupled_radius"]) + prefix.GUARD
    print(len(controls), "physical controls", max(float(r["raw"]) for r in controls))
    rows = prefix.read(DATA / "taylor.csv")
    assert [(float(r["t"]), r["label"]) for r in rows] == [
        (t, l) for t in CHECK for l in ("loose", "main", "tight")
    ]
    last = 0.0
    for r in rows:
        t = float(r["t"])
        _, k, d = coupled.degree(8, t, float(r["budget"]))
        assert int(r["degree"]) == k and abs(float(r["tail"]) - d) < 1.0e-15
        bound = d + float(r["rounding"])
        assert bound >= d and 0 < float(r["rss"]) < 1024
        if r["label"] != "loose":
            assert 0 <= float(r["difference"]) <= last + bound + 1.0e-12
        if r["label"] == "main":
            radius = np.sqrt(256 * (float(r["residual"]) + bound)) + (1 + np.sqrt(2)) * float(
                r["sign"]
            )
            assert abs(radius - float(r["radius"])) < 1.0e-14
        last = bound
    print(len(rows), "Taylor ranks and convergence controls")
    schmidt.audit()
    from . import sharper

    sharper.audit()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    if p.parse_args().run:
        observations()
    audit()
