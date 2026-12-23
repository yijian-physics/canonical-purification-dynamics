"""Post-hoc intervals using only observer quantities. See phase.md."""

from math import sqrt
import argparse
from pathlib import Path
from .layer import DATA, ref, protocol


def constants(n, t):
    if n < 5 or n % 2 == 0 or not 0 <= t <= 0.2:
        raise ValueError("odd chain of at least five spins and short nonnegative time required")
    m = n // 2
    edges = 2 * m
    cd = 4 * 1.8**2 * sqrt(edges + 4 * edges**2 * t**2)
    diagonal = 8 * t * (0.8 * m * 2 * sqrt(2) + 0.5 * (m - 1) * 4 * 2)
    pairs = 8 * sqrt(m * 1.8**2 + 4 * (m - 1) * 0.5**2 + 4 * t**2 * (m * 1.8 + 2 * (m - 1)) ** 2)
    return cd, diagonal + pairs


def radius(n, t):
    cd, cx = constants(n, t)
    mu = 0.15 * (n - 1) * t
    jumps = 2 * t**2 * sqrt(7.48 + t**2 * 5.6**2) * sqrt(mu / 5 + mu**2 / 9)
    return sqrt(2) * (t**3 * (cd / 24 + cx / 12) + jumps)


def controls():
    for row in ref.overlap():
        yield dict(**row, refined=radius(row["n"], row["t"]))


def audit(root=DATA):
    small = ref.read(root / "overlap.csv")
    assert len(small) == 48 and {(int(r["n"]), float(r["t"]), int(r["done"])) for r in small} == {
        (n, t, j)
        for n in (5, 7, 9)
        for t in (0.001, 0.01, 0.024736842105263158, 0.04)
        for j in range(n // 2 + 1)
    }
    for r in small:
        d = radius(int(r["n"]), float(r["t"]))
        assert float(r["refined"]) == d and 0 <= float(r["raw"]) < d + ref.GUARD
    rows = []
    for budget in (60, 120):
        path = root / f"new_65_{budget}"
        a = ref.read(path / "a.csv")
        states = ref.read(path / "0.01" / "steps.csv.gz")
        assert a[-1]["digest"] == states[0]["digest"] and float(a[-1]["t"]) == 0.01
        for r in [*a, *states]:
            t = float(r["t"])
            d = radius(65, t)
            raw = float(r["error"])
            hi = raw + d + ref.GUARD
            lo = raw - d - ref.GUARD
            rows.append(
                dict(
                    budget=budget,
                    t=t,
                    k=r["k"],
                    u=r["u"],
                    digest=r["digest"],
                    raw=raw,
                    radius=d,
                    guard=ref.GUARD,
                    lower=lo,
                    upper=hi,
                    outcome="pass" if hi < 0.01 else "loss" if lo >= 0.01 else "unresolved",
                )
            )
    protocol.save(root / "phase.csv", rows)
    first = next(r for r in rows if r["outcome"] != "pass")
    print("Phase refinement, 65-site first unresolved or lost endpoint", first)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.run:
        protocol.save(args.root / "overlap.csv", list(controls()))
    if (args.root / "new_65_120" / "context.json").exists() or not args.run:
        audit(args.root)
