"""Continue a saved numerical pump root while retaining its full scored prefix."""

import argparse
import gzip
import json
from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import tn

from ..unified_siip.adaptive import Config, evolve
from ..unified_siip.solver import SolverConfig
from .adapter import Adapter
from .numerics import Correction
from .representation import score
from .study import MARKS, OUT


def load_root(path):
    packed = np.load(path)
    n = int(packed["n"])
    x = tn.MPS(n, max_bond=1)
    x.tensors = [packed[f"core{j}"] for j in range(n)]
    x.max_bond = x.bond_dimension()
    x.center = n - 1
    return float(packed["t"]), x


def extend(source, until=24.0, seconds=180.0, tag=None):
    with gzip.open(OUT / (source + ".json.gz"), "rt") as f:
        data = json.load(f)
    old = data["summary"]
    start, root = load_root(OUT / (source + "_terminal.npz"))
    if start != old["reached"] or until <= start:
        raise ValueError("continuation must follow the recorded numerical endpoint")
    opts = dict(data["adapter"])
    opts.setdefault("skip_unused_source", False)
    opts.setdefault("real_action", False)
    opts.setdefault("direct_round", False)
    opts.setdefault("state_tol", 0.0)
    opts.setdefault("force_tol", 0.0)
    opts.setdefault("predictor_kind", "legacy")
    opts["correction"] = Correction(**opts["correction"])
    adapter = Adapter(**opts)
    cfg = dict(data["config"])
    cfg["solver"] = SolverConfig(**cfg["solver"])
    config = Config(**cfg)
    last = next(r for r in reversed(data["rows"]) if r["accepted"])
    config = replace(
        config, cap=last["cap"], step=last.get("h", config.step), seconds=seconds
    )
    iterator = iter(
        evolve(
            adapter,
            until,
            config,
            checkpoints=[t for t in MARKS if start < t <= until],
            initial=root,
            start_time=start,
        )
    )
    cost = scoring = 0.0
    new = []
    issue = None
    worst = old["peak_upper"]
    snapshots = {
        "worst": load_root(OUT / (source + "_worst.npz")),
        "terminal": (start, root),
    }
    restart = None
    while True:
        tick = perf_counter()
        try:
            t, x, r = next(iterator)
        except StopIteration:
            break
        except (ValueError, ArithmeticError, MemoryError, np.linalg.LinAlgError) as exc:
            cost += perf_counter() - tick
            issue = str(exc)
            break
        cost += perf_counter() - tick
        if r["kind"] == "restart":
            restart = dict(r, t=t)
            continue
        row = dict(
            r,
            t=t,
            bond=adapter.bond(x),
            seconds=old["evolution_seconds"] + r["seconds"],
        )
        if r["accepted"]:
            tick = perf_counter()
            row["score"] = score(x, t, adapter.gamma, target=old["target"])
            scoring += perf_counter() - tick
            if row["score"]["upper"] > worst:
                worst = row["score"]["upper"]
                snapshots["worst"] = (t, x)
            snapshots["terminal"] = (t, x)
            if t in MARKS:
                snapshots["t" + str(t)] = (t, x)
        new.append(row)
    rows = data["rows"] + new
    accepted = [r for r in rows if r["accepted"]]
    stages = [s for r in rows for s in r.get("stages", []) if not s.get("reused")]
    end = accepted[-1]["t"]
    tag = tag or "extended_" + source
    summary = dict(
        old,
        case=tag,
        T=until,
        reached=end,
        complete=end == until,
        peak_lower=max(r["score"]["lower"] for r in accepted),
        peak_upper=max(r["score"]["upper"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        steps=len(accepted) - 1,
        rejected=sum(not r["accepted"] and "proposed" in r for r in rows),
        peak_bond=max(r["bond"] for r in accepted),
        force_calls=len(stages),
        matvecs=sum(s.get("matvecs", 0) for s in stages),
        evolution_seconds=old["evolution_seconds"] + cost,
        scoring_seconds=old["scoring_seconds"] + scoring,
        issue=issue
        or (new[-1].get("reason", new[-1]["kind"]) if end < until and new else None),
    )
    continuation = {
        "source": source,
        "from_time": start,
        "cold_force_restart": True,
        "config": asdict(config),
        "adapter": asdict(adapter),
        "restart_receipt": restart,
    }
    payload = dict(
        data,
        summary=summary,
        rows=rows,
        continuations=data.get("continuations", []) + [continuation],
    )
    dest = OUT / (tag + ".json.gz")
    temp = dest.with_suffix(".tmp")
    with gzip.open(temp, "wt") as f:
        json.dump(payload, f, allow_nan=False, default=lambda z: z.item())
    temp.replace(dest)
    for label, (t, x) in snapshots.items():
        np.savez_compressed(
            OUT / (tag + "_" + label + ".npz"),
            t=t,
            n=x.n,
            **{f"core{j}": a for j, a in enumerate(x.tensors)},
        )
    print(json.dumps(summary, default=lambda z: z.item()), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--until", type=float, default=24.0)
    p.add_argument("--seconds", type=float, default=180.0)
    p.add_argument("--tag")
    a = p.parse_args()
    extend(a.source, a.until, a.seconds, a.tag)
