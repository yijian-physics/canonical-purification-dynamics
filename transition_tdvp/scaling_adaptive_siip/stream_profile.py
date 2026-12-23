"""Nested traced-allocation peaks on physical spatial stages, separated from timing."""

from contextlib import ExitStack, contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tracemalloc
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..adaptive_spatial_siip.crossing import anchors, exposure
from ..adaptive_spatial_siip.transfer_scale import grid, scale_input
from ..compact_siip import adaptive, scaling, stream
from ..dynamical_markov.model import X, generator, terms
from ..pump_scaling import kernels


HERE = Path(__file__).resolve().parent


def sources():
    for row in (HERE / "frozen.sha256").read_text().splitlines():
        expected, path = row.split()
        assert hashlib.sha256((HERE.parents[1] / path).read_bytes()).hexdigest() == expected
    files = (
        Path(__file__),
        HERE / "frozen.sha256",
        HERE.parent / "dynamical_markov/model.py",
        HERE.parent / "adaptive_spatial_siip/crossing.py",
        HERE.parent / "adaptive_spatial_siip/crossing_reference.py",
        HERE.parent / "adaptive_spatial_siip/transfer_scale.py",
    )
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def describe(tensors):
    return dict(
        shapes=[list(a.shape) for a in tensors],
        dtype=sorted({a.dtype.name for a in tensors}),
        nbytes=sum(a.nbytes for a in tensors),
    )


class Trace:
    """Preserve a parent's running peak across each nested tracemalloc reset."""

    def __init__(self):
        self.stack = []
        self.rows = {}

    def update(self):
        current, peak = tracemalloc.get_traced_memory()
        if self.stack:
            self.stack[-1] = max(self.stack[-1], peak)
        tracemalloc.reset_peak()
        return current

    @contextmanager
    def stage(self, name):
        before = self.update()
        self.stack.append(before)
        data = {}
        yield data
        self.update()
        peak = self.stack.pop()
        if self.stack:
            self.stack[-1] = max(self.stack[-1], peak)
        row = self.rows.setdefault(name, dict(calls=0, extra=0))
        row["calls"] += 1
        if peak - before >= row["extra"]:
            row.update(extra=peak - before, live_before=before, live_peak=peak, **data)


def profile(alg, task):
    tr = Trace()
    p = alg.Policy()

    def wrap(owner, attr, label, start=None, end=None):
        fn = getattr(owner, attr)

        def instrument(*args, **kw):
            name = label(*args) if callable(label) else label
            with tr.stage(name) as meta:
                if start:
                    meta.update(start(*args))
                result = fn(*args, **kw)
                if end:
                    meta.update(end(result))
            return result

        stack.enter_context(patch.object(owner, attr, instrument))

    def force(r, x, *rest):
        return "Newton.force" if rest else "A.force"

    def mix(r, x, *terms):
        if r.engine == "midpoint":
            return "Newton.mix"
        return "RK.sum" if len(terms) > 1 else "RK.trial"

    def trajectory(r, x, *args):
        return dict(x=describe(x.tensors), increments=[describe(a.tensors) for _, a in args])

    def act(self, v):
        fixed = self.blocks if isinstance(self, scaling.Tiled) and self.cache else []
        return dict(input=describe([v]), pivot_cache=describe(fixed))

    def train(self, v):
        return dict(input=describe([v]), train=describe(self.train.tensors), ops=describe(self.ops))

    def solve(apply, b, *args):
        return dict(rhs=describe([b]))

    def output(value):
        return dict(output=describe(value.tensors))

    def tile(a, *args):
        return dict(arms=describe([a.L, a.R]), center=describe([a.y]))

    with ExitStack() as stack:
        wrap(alg.Runner, "force", force, lambda r, x, *a: dict(root=describe(x.tensors)), output)
        wrap(alg.Runner, "mix", mix, trajectory, output)
        wrap(adaptive.tn, "add", "direct_sum", end=output)
        wrap(adaptive, "make_space", "frame", end=lambda z: dict(dimension=z.dimension))
        wrap(adaptive, "round_root", "round_root", lambda x, *a: dict(raw=describe(x.tensors)))
        wrap(kernels, "_round_pauli", "round", lambda y, *a: dict(raw=describe(y.tensors)))
        wrap(
            alg.RealAction,
            "finish",
            "real.retract",
            lambda a, v, *args: dict(raw=describe(a.train.tensors), coordinates=describe([v])),
        )
        wrap(
            kernels if alg is adaptive else scaling,
            "round_tangent",
            "tile.retract",
            lambda z, v, *args: dict(coordinates=describe([v])),
        )
        if alg is scaling:
            wrap(
                scaling,
                "_round_pauli",
                "incremental_round",
                lambda y, *a: dict(raw=describe(y.tensors)),
            )
        wrap(
            alg,
            "solve",
            "MINRES",
            solve,
            lambda pair: dict(iterations=pair[1]["iterations"], matvecs=pair[1]["matvecs"]),
        )
        wrap(alg.Tiled, "__call__", "tile.action", act)
        wrap(alg.Tiled, "source", "tile.source", tile)
        wrap(alg.RealAction, "__call__", "real.action", train)
        wrap(adaptive.FactorizedSource, "__call__", "old.source")
        wrap(stream, "project", "stream.source")
        wrap(adaptive, "implicit", "Newton.channel")
        if task == "pump16":
            y, clocks, g, _ = scale_input(grid()[15])

            class Single(alg.Runner):
                def force(self, x, target=None):
                    super().force(x)
                    raise StopIteration

            r = Single(p, None)
            r.accept(clocks[0], y)
            tracemalloc.start()
            with tr.stage("pump.first_force"):
                try:
                    r.coupled(clocks, g)
                except StopIteration:
                    pass
            assert r.info["forces"] == 1
        else:
            n = 7
            h, j = terms(n, 0.5)
            tracemalloc.start()
            with tr.stage("cross.A") as meta:
                states, stats = alg.evolve(
                    None, anchors(n, 0.2), generator(n, h, j), strings=(h, j), policy=p
                )
                assert stats["status"] == "complete"
                meta.update(
                    history_bytes=sum(a.nbytes for _, y in states for a in y),
                    seconds=stats["seconds"],
                    states=len(states),
                )
            with tr.stage("cross.B") as meta:
                z = [a.copy() for a in states[-1][1]]
                channel, stats = alg.expose(z, {0: X, 2: X}, exposure(0.2, 9.0)[0], policy=p)
                assert stats["status"] == "complete" and stats["backend"] == "midpoint"
                meta.update(seconds=stats["seconds"], forces=stats["forces"])
        tracemalloc.stop()
    rss = scaling.rss()
    start = perf_counter()
    if task == "cross7":
        from ..adaptive_spatial_siip.crossing_reference import score

        scores = [dict(phase="A", t=t, **score(y, 0.5, t)) for t, y in states]
        scores.extend(
            dict(phase="B", t=0.2, u=u, **score(y, 0.5, 0.2, k=0, u=u)) for u, y in channel
        )
    else:
        from ..adaptive_spatial_siip.transfer_scale import scale_scores

        scores = scale_scores(grid()[15], [(clocks[0], y), *r.states])
    return dict(
        module=alg.__name__,
        task=task,
        stages=tr.rows,
        rss_mib=rss,
        sources=sources(),
        scores=scores,
        observer_s=perf_counter() - start,
        observer_rss_mib=scaling.rss(),
    )


def replay(out, run=False):
    if run:
        out.mkdir(parents=True, exist_ok=False)
    for task in ("cross7", "pump16"):
        for alg in (adaptive, scaling):
            tag = alg.__name__.split(".")[-1]
            path = out / f"{task}_{tag}.json"
            if run:
                subprocess.run(
                    [sys.executable, "-m", __spec__.name, "--worker", task, tag, str(path)],
                    check=True,
                )
            rec = json.loads(path.read_text())
            assert (
                rec["module"] == alg.__name__
                and rec["task"] == task
                and rec["sources"] == sources()
            )
            rows = rec["stages"]
            check = rec["scores"]
            assert rec["observer_s"] > 0 and rec["observer_rss_mib"] >= rec["rss_mib"]
            if task == "cross7":
                assert len(check) == rows["cross.A"]["states"] + 2
                assert all(r["delta"] == 2.0e-6 and r["error"] + r["delta"] < 0.01 for r in check)
                assert [r["u"] for r in check if r["phase"] == "B"] == [0.0, exposure(0.2, 9.0)[0]]
            else:
                assert len(check) == 2
                assert all(
                    r["t"] == 4.0 and r["error"] + r["radius"] + 2.0e-6 < 0.01 for r in check
                )
            for name, data in rows.items():
                assert (
                    data["calls"] > 0 and data["live_peak"] == data["extra"] + data["live_before"]
                )
            assert rows["MINRES"]["calls"] == rows["A.force"]["calls"] + rows.get(
                "Newton.force", {}
            ).get("calls", 0)
            if task == "cross7":
                assert rows["tile.retract"]["calls"] == rows["MINRES"]["calls"]
                assert rows["cross.B"]["forces"] == rows["Newton.force"]["calls"]
                assert rows["cross.A"]["states"] - 2 == rows["RK.sum"]["calls"]
                assert (alg is scaling) == ("incremental_round" in rows)
                assert rows["tile.action"]["pivot_cache"]["nbytes"] == (
                    3 * 16 * 4**6 if alg is scaling else 0
                )
            else:
                assert rows["real.retract"]["calls"] == 1
                assert rows["real.action"]["calls"] == rows["MINRES"]["matvecs"] + 1
                assert rows["stream.source" if alg is scaling else "old.source"]["calls"] == 1
            print(
                task,
                tag,
                round(rec["rss_mib"], 1),
                {k: round(v["extra"] / 2**20, 2) for k, v in rows.items()},
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "stream_profiles")
    p.add_argument("--worker", nargs=3)
    p.add_argument("--run", action="store_true")
    args = p.parse_args()
    if args.worker:
        task, tag, path = args.worker
        payload = profile({"adaptive": adaptive, "scaling": scaling}[tag], task)
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    else:
        replay(args.out, args.run)
