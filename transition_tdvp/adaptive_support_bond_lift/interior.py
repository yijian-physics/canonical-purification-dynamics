"""Cold high-loss diagnosis. Project exact and predicted columns into the same gauge."""

import json, threading
import numpy as np
from time import perf_counter as now
from .solver import Adaptive, propose, base, rows, norm, adj, old
from .pilot import read, inputs, HERE, m


def one(r):
    n, v, t, p, _ = r["row"]
    y, j, _, prep, (a, x, _) = inputs.prepare(r["row"], None)
    assert inputs.digest(y) == r["sha"]
    z = m.ref.root(a + m.Q * (m.flip(a, j, 2) - a))
    l, w = 0, 6
    assert n == 7 and l == old.start(n, j, 2, w)
    start = now()
    ctl = Adaptive(n, y=y)
    ctl.y.move_center(j)
    K = [np.sqrt(1 - m.Q) * np.eye(4), np.sqrt(m.Q) * np.eye(4)[::-1]]
    u, g, targ, queries = propose(ctl.y, j, 2, K, l, w, l, w)
    fit = now() - start
    start = now()
    # The one exterior site is right-canonical, even when the exterior has
    # fewer than four active columns. Retain the complementary error too.
    V = ctl.y.tensors[-1][:, :, 0]
    X, T = rows(u, 0, w), rows(targ, 0, w)
    A, Z = [m.unfold(b, n, l, w) for b in (x, z)]
    assert norm(X @ V - A) < 1e-8 and norm(V @ adj(V) - np.eye(len(V))) < 1e-8
    action = g.act(X[None])[0]
    pred = T @ V
    pre = norm(action @ V - Z)
    # Offline exact columns, never routed back into the simulation.
    opt = base.compact(X, Z @ adj(V))
    best = norm(opt.act(X[None])[0] @ V - Z)
    Q = g.basis

    def outside(a):
        return norm(a - Q @ (adj(Q) @ a))

    return dict(
        row=r["row"],
        sha=r["sha"],
        best=best,
        pre=pre,
        delta=norm(pred - Z),
        train=norm(action - T),
        nonlocal_projection=norm(Z - Z @ adj(V) @ V),
        target_norm=norm(T),
        cosine=np.vdot(action @ V - pred, pred - Z).real / (norm(action - T) * norm(pred - Z)),
        outside=outside(Z),
        inside=norm(adj(Q) @ (action @ V - Z)),
        rank=len(g.rotation),
        oracle_rank=len(opt.rotation),
        oracle_defect=old.defect(opt),
        fit_s=fit,
        analysis_s=now() - start,
        prep_s=prep,
        rss=m.rss(),
    )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    data = [one(r) for r in read() if r["row"][-1] == "high"]
    (HERE / "interior.json").write_text(
        json.dumps(data, default=lambda x: x.item(), allow_nan=False, indent=1) + "\n"
    )
    for k in (
        "best",
        "pre",
        "delta",
        "train",
        "outside",
        "inside",
        "rank",
        "cosine",
        "nonlocal_projection",
    ):
        print(k, min(r[k] for r in data), max(r[k] for r in data))
