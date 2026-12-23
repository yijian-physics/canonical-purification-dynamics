"""New policy, cold factorial controls and separate fixed-geometry observer."""

from hashlib import sha256
from pathlib import Path
import numpy as np
from . import baseline as b, observer
from .baseline import HERE, old, obs


def source():
    ids = b.source()
    for p in (
        Path(__file__),
        HERE / "observer.py",
        HERE / "PLAN.md",
        HERE.parent / "solver.py",
        HERE.parent / "response.py",
    ):
        ids[str(p.relative_to(HERE.parents[2]))] = sha256(p.read_bytes()).hexdigest()
    return ids


def controls(group, name, mode, seed, d):
    fresh = group in ("fresh", "padfresh")
    first = next(s for g, n, m, s in b.inventory(fresh) if (g, n, m) == (group, name, mode))
    return seed == first and (d in (0, 16) or group == "swap")


def arms(*key):
    return ("joint", "predict", "drift") if controls(*key) else ("joint",)


def compare(*key):
    return controls(*key) and key[1] in ("strong", "early", "interacting", "matched")


def solve(variant, y, j):
    from ..solver import Lift

    t = old.tick()
    a = Lift(len(y), arm=variant, y=y)
    setup = old.tick() - t
    try:
        l, w, g, _ = a.step(old.Op("mix", j, 2, old.br.A))
    except (MemoryError, np.linalg.LinAlgError, ArithmeticError) as exc:
        elapsed = old.tick() - t
        report = dict(
            arm=variant,
            cost=elapsed,
            setup_s=setup,
            backend="unitary",
            status=type(exc).__name__,
            reason=str(exc),
            failed=a.failed,
            bill=a.bill(),
        )
        assert old.digest(y) == old.digest(a.y.tensors) or obs.distance(obs.tt(y), a.y) < 1e-7
        return [(0.0, y)], None, report
    elapsed = old.tick() - t
    entry = a.history[-1]
    stats = dict(
        arm=variant,
        cost=elapsed,
        setup_s=setup,
        backend="unitary",
        status="complete",
        left=l,
        w=w,
        r=entry["chosen_r"],
        query_lo=entry["off"],
        query_r=entry["r"],
        entry=entry,
        bill=a.bill(),
        residual=g.residual,
        split_rank=max(c.shape[-1] for c in a.y.tensors[l : l + w - 1]),
    )
    return [(0.0, y), (old.br.S, a.y.tensors)], g, stats


def launch(folder, group, name, mode, seed):
    identity = source()
    fresh = group in ("fresh", "padfresh")
    jobs = list(b.inventory(fresh))
    index = jobs.index((group, name, mode, seed))
    dest = old.destination("baseline-held" if fresh else "baseline-replay", index, folder)
    prior = {a["d"]: a for a in old.read(dest)}
    init = {}
    for f, d, ops, prep, err in b.frames(group, name, mode, seed):
        key = group, name, mode, seed, d
        s = prior[d]
        stamp = old.tick()
        h = old.digest(f.raw)
        first_hash = h
        change = 0.0
        if h != s["setup_digest"]:
            with np.load(b.cachepath(folder, *key), allow_pickle=False) as z:
                saved = [z[f"arr_{i}"] for i in range(len(f.raw))]
            change = obs.distance(obs.tt(saved), obs.tt(f.raw))
            assert change < 1e-10
            f.raw = saved
            h = old.digest(saved)
        assert h == s["setup_digest"] and ops == s["ops"]
        o = obs.Observe(f, init)
        init.setdefault("raw", f.raw)
        check = observer.check_conversion(f, o)
        margin = s["margin"]
        common = f.observation + old.tick() - stamp
        rows = []
        for variant in arms(*key):
            trial = solve(variant, f.raw, f.j)
            rows.append(b.score(variant, trial, o, h, common if not rows else 0.0, prep, margin))
            del trial
        diagnostic = observer.matched(f) if compare(*key) else None
        print(*key, [(r["arm"], r["decision"], round(r["cost"], 3)) for r in rows], flush=True)
        yield b.archive.record(
            group,
            name,
            mode,
            seed,
            f,
            d,
            ops,
            prep,
            s["conversion"],
            h,
            o,
            rows,
            identity,
            dict(
                check=check,
                first_hash=first_hash,
                gauge_change=change,
                fresh_conversion=err,
                matched=diagnostic,
            ),
        )


if __name__ == "__main__":
    b.run(__spec__.name, launch)
