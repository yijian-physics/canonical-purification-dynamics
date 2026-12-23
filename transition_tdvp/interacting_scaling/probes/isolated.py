"""Matched finite-channel exposures, with all accepted signed prefixes."""

import csv, sys
from time import perf_counter as now
import numpy as np
from .observe import (
    GUARD,
    BUDGET,
    BRIDGE,
    file,
    save,
    initialize,
    ref,
    model,
    lift,
    bridge,
    geometry,
    joins,
    interior,
    digest,
    window,
    widths,
    unfold,
    matrix_to_mpo,
    norm,
    exact_op,
)
from .update import apply, size, tt
from ...adaptive_spatial_siip.crossing_reference import matrix
from ...adaptive_spatial_siip.bridge import _target
from ...dynamical_markov.spatial_reference import chain_distance
from ...cmi_loss_complexity.scramble import physics


def cases():
    with (interior.HERE / "probes.csv").open() as f:
        original = sorted(
            [
                (int(r["n"]), float(r["v"]), float(r["t"]))
                for r in csv.DictReader(f)
                if r["bin"] == "high"
            ]
        )
    assert len(original) == 12
    return original + [(7, 1.3, 0.85), (7, 1.5, 0.85), (9, 1.4, 0.85)]


def sample(path, row, target, end, budget, margin=GUARD):
    row["trace"] = [[u, chain_distance(a, target(u)), size(a)["rank"]] for u, a in path]
    row["peak"] = max(q[1] for q in row["trace"]) + margin
    row["pass"] = bool(
        row["status"] == "complete"
        and row["seconds"] <= budget
        and path[-1][0] == end
        and row["peak"] < 0.01
    )
    return row


def interior_case(n, v, t, arms):
    tic = now()
    a = ref.rho(n, v, t)
    x = ref.root(a)
    y = matrix_to_mpo(x, n).tensors
    gap = norm(matrix(y) - x)
    assert gap < 1e-10
    j = n // 2 - 1
    incoming = digest(y)
    prep = now() - tic
    tic = now()
    rows = []
    for arm in arms:
        path, row, g = apply(y, j, 2, bridge.S, arm, BUDGET)
        assert digest(y) == incoming
        rows.append((path, row, g))
    b = exact_op(a, lift.Op("mix", j, 2, bridge.A))
    z = ref.root(b)
    geo = [window(a, b, x, z, j, 2, w) for w in widths(n)]

    def target(u):
        if u == bridge.S:
            return z
        if u == 0.0:
            return x
        return ref.root(exact_op(a, lift.Op("mix", j, 2, -0.5 * np.expm1(-2 * u))))

    results = []
    for path, row, g in rows:
        row["trace"] = [[u, norm(matrix(p) - target(u)), size(p)["rank"]] for u, p in path]
        row["peak"] = max(q[1] for q in row["trace"]) + GUARD
        row["pass"] = bool(
            row["status"] == "complete"
            and row["seconds"] <= BUDGET
            and path[-1][0] == bridge.S
            and row["peak"] < 0.01
        )
        if g:
            l, w = row["left"], row["w"]
            row["pre"] = norm(g.act(unfold(x, n, l, w)[None])[0] - unfold(z, n, l, w))
            row["chosen"] = window(a, b, x, z, j, 2, w, l)
        else:
            yy = matrix(path[-1][1])
            row["density_defect"] = norm(yy @ yy - b)
            row["relative_defect"] = row["density_defect"] / norm(b - a)
        results.append(row)

    def stat(y):
        r = interior.stats(y, n)
        return [r["rank"], r["norm"]]

    profile = dict(
        root=stat(x),
        target=stat(z),
        update=stat(z - x),
        velocity=interior.differential(a, lift.flip(a, j, 2) - a, n),
    )
    return dict(
        n=n,
        v=v,
        t=t,
        p=0.0,
        j=j,
        geom=geo,
        profile=profile,
        methods=results,
        prep=prep,
        gap=gap,
        digest=incoming,
        observer=now() - tic - sum(r["seconds"] for r in results),
        **size(y),
    )


def bridge_case(n, v, t, arms):
    tic = now()
    p = 0.5 if t == model.TC else -np.expm1(-t)
    a, x, y, prep = joins.prepare(n, v, t, p)
    incoming = digest(y)
    exact = matrix_to_mpo(x, n).tensors
    radius = norm(matrix(exact) - x)
    bridge.gatecheck(x)
    geom = []
    for w in (4, 6, 8):
        ci, co, loss = bridge.losses(a, n, w // 2)
        opt = geometry.optimum(x, n, w // 2)
        geom.append(dict(ci=ci, co=co, loss=loss, w=w, opt=opt, excluded=opt > 0.02))
    results = []
    for arm in arms:
        path, row, g = apply(y, n - 1, 2, bridge.S, arm, BUDGET)
        assert digest(y) == incoming
        if g:
            assert row["left"] == n - row["w"] // 2
            row["pre"], _ = geometry.active_action(x, n, row["w"] // 2, g)
        results.append(
            sample(path, row, lambda u: _target(exact, u), bridge.S, BUDGET, 2 * (GUARD + radius))
        )
    return dict(
        n=n,
        total=2 * n,
        v=v,
        t=t,
        p=p,
        geom=geom,
        methods=results,
        prep=prep,
        radius=radius,
        digest=incoming,
        observer=now() - tic - prep - sum(r["seconds"] for r in results),
        **size(y),
    )


def scramble(depth):
    tic = now()
    frame = physics.make("strong")
    for i, layer in enumerate(physics.sequence("strong", "change", 120197)):
        frame.rotate(layer)
        if i == depth:
            break
    gap = frame.export()
    g4 = frame.geometry(4)
    g6 = frame.geometry(6)
    prep = now() - tic
    digest0 = digest(frame.raw)
    results = []
    for arm in ("ranked", "lift"):
        path, row, g = apply(frame.raw, frame.j, 2, bridge.S, arm, BUDGET)
        assert digest(frame.raw) == digest0
        if g:
            row["pre"] = frame.apply(g, row["w"])
        results.append(sample(path, row, frame.target, bridge.S, BUDGET))
    return dict(
        n=frame.n,
        depth=depth,
        methods=results,
        digest=digest0,
        prep=prep,
        gap=gap,
        geom=[g4, g6],
        spec=frame.spectra(),
        root=interior.stats(frame.x[0], frame.n),
        observer=now() - tic - prep - sum(r["seconds"] for r in results),
        **size(frame.raw),
    )


def jobs():
    for i, (n, v, t) in enumerate(cases()):
        arms = ["lift", "ranked", "relaxed"]
        if n == 9:
            arms.append("round")
        yield f"inside-{i}", interior_case, (n, v, t, arms)
    for depth in (0, 1, 8):
        yield f"scramble-{depth}", scramble, (depth,)
    for n in [5, 7]:
        for i, t in enumerate(BRIDGE):
            arms = ["lift", "ranked"]
            if t == model.TC and n == 5:
                arms.append("disabled")
            yield f"join-{n}-{i}", bridge_case, (n, 0.5, t, arms)
    for i in range(3):
        arms = ["ranked", "relaxed"]
        yield f"repeat-{i}", interior_case, (7, 1.4, 0.85, arms if i % 2 == 0 else arms[::-1])


if __name__ == "__main__":
    initialize()
    for label, fn, args in jobs():
        if file(label).exists() or (
            sys.argv[1:] and not any(label.startswith(k) for k in sys.argv[1:])
        ):
            continue
        print(label, flush=True)
        save(label, fn(*args))
