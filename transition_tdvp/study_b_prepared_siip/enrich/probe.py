"""Cold diagnostic of selective residual enrichment. No change to exposed policy."""

import json
import sys
from pathlib import Path
from time import perf_counter as now
from time import process_time

import numpy as np

from ...compact_siip import defect
from .. import driver as dr
from ..solver import Policy, expose, old, rank_tail, ranked, tn

HERE = Path(__file__).parent
KEYS = ("i9v1.4t0.85", "s9v0.5")
MODES = ("limited", "expanded", "select", "uniform")
norm = np.linalg.norm


def projector(frame, rhs, cap):
    """Retain all one-site motion and leading left innovations of the residual."""
    blocks = []
    for j, (q, cols) in enumerate(frame.shapes):
        span = slice(frame.offsets[j], frame.offsets[j + 1])
        b = rhs[span].reshape(q, cols)
        right = frame.right.tensors[j + 1].real.reshape(-1, cols)
        left = frame.left.tensors[j].real.reshape(q, -1) if j == frame.n - 2 else None
        missing = b - b @ right.T @ right
        if left is not None:
            missing -= left @ (left.T @ missing)
        u, s, _ = np.linalg.svd(missing, full_matrices=False)
        take = min(max(0, cap - len(right)), np.count_nonzero(s > norm(rhs) * 1.0e-11))
        u = u[:, :take]
        if left is not None:
            u = np.column_stack((left, u))
            u = np.linalg.qr(u)[0]
        blocks.append((span, right, u, int(take)))

    def project(v):
        out = v.copy()
        for span, r, u, count in blocks:
            a = out[span].reshape(-1, r.shape[1])
            d = a - a @ r.T @ r
            a -= d - u @ (u.T @ d)
        return out

    return project, [b[-1] for b in blocks]


def update(y, op, end, mode):
    cap = 36 if mode == "limited" else 76
    wide = mode == "uniform"
    path, first = expose(
        y,
        op,
        end,
        policy=Policy(cap=76 if wide else 36, steps=1, adaptive=False, tighten=False),
        seconds=180,
    )
    assert first["status"] == "complete" and not first["orbit_allowed"]
    z = old.tt(path[-1][1])
    x, shift, _, _ = rank_tail.compress(old.tt(y), 76, 0.0019, 4)
    rails = list(old.jump_cores(len(y), op))
    p = dr.probability(end)
    rails[0][0, :, :, 0] *= p
    rails[0][0, :, :, 1] *= -(1 - p)
    s = old.make_space(z)
    a = ranked.scaling.Tiled(s, z)
    b = a.source(old.Rails(rails), x) - a.source(
        old.Rails([np.eye(4).reshape(1, 4, 4, 1)] * len(y))
    )
    start = now()
    proj, count = projector(s.frame, b, cap) if mode == "select" else (lambda v: v, [])
    rhs = proj(b)
    select = now() - start
    t = now()
    v, log = ranked.scaling.solve(
        lambda w: proj(a(proj(w))), rhs, config=ranked.SolverConfig(iterations=15, rtol=0.006)
    )
    elapsed = now() - t
    v = proj(v)
    _, missing, cuts = defect.split(s.frame, b)
    resid = norm(a(v) - b) / norm(b)
    vel, info = ranked.round_tangent(s, v, 2 * cap, return_info=True)
    root = tn.add(z, vel)
    result, cut, _, _ = rank_tail.compress(root, cap, 0.0007, 4)
    return result.tensors, {
        "cap": cap,
        "first": first,
        "middle": dr.profile(z.tensors),
        "shift": shift,
        "norm": norm(b),
        "missing": missing,
        "cuts": cuts,
        "counts": count,
        "dropped": norm(b - rhs),
        "select": select,
        "solve": elapsed,
        "projected": log["relative_residual"],
        "residual": resid,
        "iterations": log["iterations"],
        "matvecs": log["matvecs"] + 1,
        "velocity": vel.bond_dimension(),
        "work": root.bond_dimension(),
        "retraction": cut,
        "force_cut": info["force_cut_norm"],
    }


def run(key, mode):
    assert key in KEYS and mode in MODES
    t = now()
    q = dr.Small(key)
    y = [a.copy() for a in q.initial]
    j, p = q.row["j"], q.row["p"]
    load = now() - t
    t = now()
    before = dr.record(q, y, j, 0.0, 0.0, "input")
    t0, c0 = now(), process_time()
    end, flip = dr.exposure(p)
    assert not flip
    z, details = update(y, {j: dr.X, j + q.d - 1: dr.X}, end, mode)
    wall, cpu = now() - t0, process_time() - c0
    rss = dr.rss()
    after = dr.record(q, z, j, end, p, "mix")
    assert before["digest"] == dr.digest(y) == q.row["hash"]
    return dict(
        key=key,
        mode=mode,
        load=load,
        before=before,
        after=after,
        wall=wall,
        cpu=cpu,
        observer=now() - t - wall,
        rss=rss,
        worker_rss=dr.rss(),
        **details,
    )


if __name__ == "__main__":
    dr.initialize()
    key, mode = sys.argv[1:3]
    rec = run(key, mode)
    print(
        key,
        mode,
        rec["wall"],
        rec["after"]["upper"],
        rec["after"]["bonds"],
        rec["counts"],
        rec["residual"],
        flush=True,
    )
    if "--save" in sys.argv:
        (HERE / f"{key}-{mode}.json").write_text(
            json.dumps(rec, default=dr.scalar, indent=2, allow_nan=False) + "\n"
        )
