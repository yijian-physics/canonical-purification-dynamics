"""Paired finite exposures and independent checks at fixed loss."""

from time import perf_counter as now
import numpy as np
from .observe import (
    initialize,
    HERE,
    file,
    save,
    GUARD,
    BUDGET,
    bridge,
    ref,
    model,
    matrix_to_mpo,
    digest,
    exact_op,
    lift,
    norm,
    unfold,
    optimum,
    widths,
)
from .isolated import cases, apply, size, matrix, sample
from .trial import expose
from ...cmi_loss_complexity.scramble.extend import Exterior


def compare(i, repeat):
    n, v, t = cases()[i]
    j = n // 2 - 1
    tic = now()
    a = ref.rho(n, v, t)
    x = ref.root(a)
    y = matrix_to_mpo(x, n).tensors
    h = digest(y)
    prep = now() - tic
    b = exact_op(a, lift.Op("mix", j, 2, bridge.A))
    z = ref.root(b)
    results = []
    order = ["ranked", "trial"] if i == 6 else ["trial"]
    for arm in order[:: (-1 if repeat % 2 else 1)]:
        if arm == "ranked":
            path, row, _ = apply(y, j, 2, bridge.S, "ranked", BUDGET)
        else:
            path, row = expose(y, {j: model.X, j + 1: model.X}, bridge.S, BUDGET)
        assert h == digest(y)
        assert row["backend"] == "midpoint" and [u for u, _ in path] == [0.0, bridge.S]
        yy = matrix(path[-1][1])
        row["pre"] = norm(matrix(path[0][1]) - x)
        row["peak"] = max(row["pre"], norm(yy - z)) + GUARD
        row["pass"] = bool(
            row["seconds"] <= BUDGET and row["peak"] < 0.01 and row["status"] == "complete"
        )
        row["relative_defect"] = norm(yy @ yy - b) / norm(b - a)
        results.append(row)
    return dict(
        n=n,
        v=v,
        t=t,
        digest=h,
        prep=prep,
        observer=now() - tic - prep - sum(q["seconds"] for q in results),
        methods=results,
    )


def exterior(depth):
    tic = now()
    f = Exterior()
    rng = np.random.default_rng(120215)
    for d in range(depth):
        f.layer(rng, d)
    gap = f.export()
    rows = []
    h = digest(f.raw)
    prep = now() - tic
    for arm in ("ranked", "lift"):
        path, row, g = apply(f.raw, f.j, 2, bridge.S, arm, BUDGET)
        assert digest(f.raw) == h
        if g:
            assert row["left"] + row["w"] <= 6
            row["pre"] = f.apply(g, row["w"])
        rows.append(sample(path, row, f.target, bridge.S, BUDGET))
    return dict(
        n=len(f.raw),
        depth=depth,
        methods=rows,
        digest=h,
        prep=prep,
        gap=gap,
        geom=[f.geometry(4), f.geometry(6)],
        spec=f.spectra(),
        window=f.window_error,
        iso=f.drift,
        observer=now() - tic - prep - sum(r["seconds"] for r in rows),
        **size(f.raw),
    )


def placement(n, v):
    tic = now()
    a = ref.rho(n, v, model.TC)
    records = []
    for op in lift.reconstruct(n, model.TC):
        assert op.kind == "mix" and op.arg == 0.5
        b = exact_op(a, op)
        x, z = ref.root(a), ref.root(b)
        for w in widths(n):
            starts = range(max(0, op.j + op.width - w), min(op.j, n - w) + 1)
            errors = [optimum(unfold(x, n, s, w), unfold(z, n, s, w)) for s in starts]
            records.append(
                dict(j=op.j, w=w, starts=list(starts), errors=errors, excluded=min(errors) > 0.02)
            )
        a = b
    return dict(n=n, v=v, t=model.TC, rows=records, observer=now() - tic)


def jobs():
    for i in range(14):
        for r in range(3 if i == 6 else 1):
            yield f"trial-{i}-{r}", compare, (i, r)
    for depth in [0, 8]:
        yield f"exterior-{depth}", exterior, (depth,)
    for n in [7, 9]:
        for v in [0.5, 1.4]:
            yield f"place-{n}-{v}", placement, (n, v)


if __name__ == "__main__":
    initialize()
    for label, fn, args in jobs():
        if not file(label).exists():
            save(label, fn(*args))
