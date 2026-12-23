"""Frozen-frame tests. None of these data enter policy selection."""

import csv
import hashlib
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..adaptive_spatial_siip.crossing import exposure, save
from ..adaptive_spatial_siip.diagnostic_metric import diagonal
from ..compact_siip import defect, scaling, site
from ..compact_siip.tiles import Rails
from ..dynamical_markov.model import X, generator, terms, TIMES, TC
from ..general_offcritical.solver import solve
from ..pump_scaling.kernels import make_space, round_tangent
from ..unified_siip.solver import SolverConfig

HERE = Path(__file__).resolve().parent
OUT = HERE / "diagnosis"


def transformed(A, b, scale, steps=48, tol=2.0e-5):
    """Positive diagonal congruence, also valid for indefinite K."""
    if not np.isfinite(scale).all() or np.min(scale) <= 0:
        raise ValueError("positive finite scaling required")
    v, log = solve(
        lambda q: scale * A(scale * q), b * scale, config=SolverConfig(iterations=steps, rtol=tol)
    )
    v *= scale
    log["unscaled"] = np.linalg.norm(A(v) - b) / max(np.linalg.norm(b), 1e-16)
    return v, log


def inspect(x, gen, t):
    for scheme in ("cold", "jacobi", "fixed12", "selected"):
        tick = perf_counter()
        z = make_space(x)
        a = scaling.Tiled(z, x)
        b = a.source(Rails(gen))
        start = perf_counter()
        selected = scaling.Selected(z.frame, b, 2e-5) if scheme == "selected" else None
        scale = 1.0
        if scheme == "jacobi":
            d = diagonal(z, x)
            scale = 1 / np.sqrt(np.maximum(d, 0.01 * np.max(d)))
        setup = perf_counter()
        if selected:
            u, log = transformed(
                lambda h: selected.read(a(selected.lift(h))), selected.read(b), 1.0
            )
            v = selected.lift(u)
            original = np.linalg.norm(a(v) - b) / np.linalg.norm(b)
        else:
            v, log = transformed(a, b, scale, steps=12 if scheme == "fixed12" else 48)
            original = log["unscaled"]
        radial = z.encode(x)
        v -= radial * (v @ radial)
        end = perf_counter()
        for cap in (4, 16, 160):
            restore = perf_counter()
            vel, cut = round_tangent(z, v, cap, return_info=True)
            elapsed = perf_counter() - restore
            local = defect.local(x.tensors, vel.tensors, gen)
            full = defect.physical(x.tensors, vel.tensors, gen)
            yield dict(
                t=t,
                method=scheme,
                cap=cap,
                dim=z.dimension,
                active=selected.dimension if selected else z.dimension,
                build_s=start - tick,
                setup_s=setup - start,
                solve_s=end - setup,
                restore_s=elapsed,
                matvecs=log["matvecs"] + 1 + int(bool(selected)),
                iterations=log["iterations"],
                inner=log["relative_residual"],
                unscaled=original,
                cut=cut["force_cut_relative"],
                **local,
                **full,
            )


def run():
    h, l = terms(5, 0.5)
    gen = list(generator(5, h, l))
    states, s = scaling.evolve(None, [0.0, *TIMES], gen, strings=(h, l))
    assert s["status"] == "complete"
    rows = []
    for t, y in states:
        if t in (0.001, 0.01, 0.2, TC, 1.2):
            rows.extend(inspect(scaling.tt(y), gen, t))
    save(OUT / "probes.csv", rows)

    # Re-evaluate identical successive Newton equations with larger Krylov spaces.
    # Only the ordinary cold 48-vector result drives the auxiliary trajectory.
    h, l = terms(7, 0.5)
    states, s = scaling.evolve(None, [0.0, *TIMES], generator(7, h, l), strings=(h, l))
    assert s["status"] == "complete"
    newtons = []
    for t, y in states:
        if t not in (0.01, 0.2, TC, 1.2):
            continue
        z = list(y)
        for j in range(3):
            k = len(newtons)

            def tested(A, b, initial=None, config=None):
                v, log = solve(A, b, config=config)
                if log["relative_residual"] > 2.0e-5:
                    u, long = solve(A, b, config=SolverConfig(iterations=144, rtol=2.0e-5))
                    drift = np.linalg.norm(u - v)
                    after = long["relative_residual"]
                    extra = long["iterations"]
                else:
                    drift = 0.0
                    after = log["relative_residual"]
                    extra = 0
                newtons.append(
                    dict(
                        t=t,
                        bath=j,
                        step=len(newtons) - k,
                        dim=len(b),
                        delta_v=drift,
                        norm_v=np.linalg.norm(v),
                        extra_iterations=extra,
                        extended=after,
                        **log,
                    )
                )
                return v, log

            with patch.object(scaling, "solve", tested):
                path, info = scaling.expose(
                    z,
                    {2 * j: X, 2 * j + 2: X},
                    exposure(t, 9.0)[0],
                    policy=scaling.Policy(inexact=0.0),
                )
            assert info["status"] == "complete"
            z = path[-1][1]
            if t > TC:
                from ..adaptive_spatial_siip.crossing import flip

                z = flip(z, {2 * j: X, 2 * j + 2: X})
    save(OUT / "newton.csv", newtons)
    (OUT / "source.txt").write_text(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + "\n")


def audit():
    assert (OUT / "source.txt").read_text().strip() == hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    with (OUT / "probes.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 and len({(r["method"], r["t"], r["cap"]) for r in rows}) == 60
    for r in rows:
        assert int(r["active"]) <= int(r["dim"]) == int(r["dimension"])
        assert float(r["local_abs"]) <= float(r["full_abs"]) + 1.0e-10
        assert (
            abs(np.hypot(float(r["retained"]), float(r["missing"])) - float(r["local_abs"]))
            < 1.0e-10
        )
    for method in ("cold", "jacobi", "fixed12", "selected"):
        g = [q for q in rows if q["method"] == method and q["cap"] == "160"]
        print(
            method,
            sum(int(q["iterations"]) for q in g),
            "iters",
            sum(float(q["unscaled"]) > 2.0e-5 for q in g),
            "misses",
            max(float(q["full"]) for q in g),
            "max physical",
        )
    with (OUT / "newton.csv").open() as f:
        r = list(csv.DictReader(f))
    assert {(float(q["t"]), int(q["bath"])) for q in r} == {
        (t, k) for t in (0.01, 0.2, TC, 1.2) for k in range(3)
    }
    misses = [q for q in r if float(q["relative_residual"]) > 2.0e-5]
    assert misses and all(int(q["iterations"]) == 48 for q in misses)
    print(
        len(r),
        "Newton calls,",
        len(misses),
        "misses,",
        sum(float(q["extended"]) > 2.0e-5 for q in misses),
        "still missing after 144",
    )


if __name__ == "__main__":
    run()
    audit()
