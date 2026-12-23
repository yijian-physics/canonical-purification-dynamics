"""Observer-only sensitivity check on cap-32 replays whose errors differ by >1e-8."""

from time import perf_counter as now
import json, threading
from dataclasses import replace
import numpy as np
from .pilot import read, inputs, HERE, m, Revised
from .solver import old, norm
from .isolated.audit import load


def differing(rows):
    archive = {tuple(r["row"]): r for r in read()}
    for a in rows:
        row = tuple(a["row"])
        if row in archive:
            b = archive[row]
            err = a["methods"]["68" if row[0] == 9 else "66"]["post"]
            if abs(err - b["errors"][0]) > 1e-8:
                yield b, err


def inspect(b, recorded):
    tic = now()
    n, v, t, p, _ = b["row"]
    y, j, _, _, (rho, x, _) = inputs.prepare(b["row"], None)
    assert inputs.digest(y) == b["sha"]
    ctl = Revised(n, y=y, policy=replace(m.local.Policy(), w=6, r=min(n - 1, 8)))
    l, w, g, _ = ctl.step(m.Op("mix", j, 2, m.Q))
    before = Revised(n, y=y)
    before.y.move_center(j)
    z = g.act(old.block(before.y, l, w))
    target = m.ref.root(rho + m.Q * (m.flip(rho, j, 2) - rho))
    start = now()
    gaps = []

    def probe(exchange=None, phase=None):
        a = z
        k = z.shape[0]
        factors = []
        before_tie = None
        local_error = None
        for i in range(w - 1):
            mat = a.reshape(4 * k, -1)
            u, s, v = np.linalg.svd(mat, full_matrices=False)
            if len(s) > 32 and exchange is None:
                gaps.append((float(s[31] - s[32]), i, float(s[31]), float(s[32])))
            take = np.arange(min(32, len(s)))
            if i == exchange:
                before_tie = float(norm(s[32:]))
                if phase is None:
                    take[-1] = 32
                else:
                    u[:, 31] = (u[:, 31] + phase * u[:, 32]) / np.sqrt(2)
                    v[31] = (v[31] + phase.conjugate() * v[32]) / np.sqrt(2)
                local_error = float(norm(mat - (u[:, take] * s[take]) @ v[take]))
            factors.append(u[:, take].reshape(k, 4, len(take)))
            a = s[take, None] * v[take]
            k = len(take)
        factors.append(a.reshape(k, 4, -1) / norm(a))
        assert abs(norm(a)) > 0
        y = before.duplicate()
        y.y.tensors[l : l + w] = factors
        return norm(m.matrix(y.y) - target), before_tie, local_error

    e, _, _ = probe()
    gap, k, s1, s2 = min(gaps)
    alt, orig, after = probe(k) if gap < 1e-12 else (None, None, None)
    rotations = []
    for delta, index, _, _ in gaps:
        if delta < 1e-12:
            for phase in (1, 1j):
                error, tail, actual = probe(index, phase)
                rotations.append(
                    dict(
                        cut=index,
                        phase=str(phase),
                        gap=delta,
                        error=error,
                        tail=tail,
                        actual=actual,
                    )
                )
    return dict(
        rotations=rotations,
        row=b["row"],
        sha=b["sha"],
        pilot=b["errors"][0],
        measured=recorded,
        observed=e,
        gap=gap,
        cut=k,
        s32=s1,
        s33=s2,
        exchange=alt,
        original_tail=orig,
        alternate_tail=after,
        setup=start - tic,
        analysis=now() - start,
        rss=m.rss(),
    )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    out = [inspect(r, e) for r, e in differing(load())]
    (HERE / "ties.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(len(out), max(r["gap"] for r in out), sum(r["exchange"] is not None for r in out))
