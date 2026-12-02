"""Continue the finer eight-site path from its latest actual stored tensor."""

from dataclasses import asdict, replace
from time import perf_counter
import gzip
import json
import numpy as np
from factor_tdvp.tangent_solver import tn
from .spin import Config, OBS, advance
from .spin_study import OUT, observe


def run():
    parent = "refined_long8_0.85"
    tag = parent + "_continued"
    dest = OUT / (tag + ".json.gz")
    if dest.exists():
        return
    with gzip.open(OUT / (parent + ".json.gz"), "rt") as f:
        old = json.load(f)
    s = old["summary"]
    if s["status"] == "complete":
        return
    cfg = replace(Config(**old["config"]), budget=130.0)
    rows = list(old["rows"])
    with np.load(OUT / (parent + ".npz")) as a:
        arrays = {k: a[k] for k in a.files}
        times = list(a["times"])
        x = tn.MPS(cfg.n, max_bond=cfg.cap)
        x.tensors = [a[f"r{len(times) - 1}_{j}"] for j in range(cfg.n)]
        x.center = cfg.n - 1
    assert times[-1] == s["reached"] == rows[-1]["t"]
    iterator = advance(x, times[-1], cfg)
    elapsed = s["evolution_seconds"]
    status = "complete"
    while True:
        start = perf_counter()
        try:
            t, x, r = next(iterator)
        except StopIteration:
            break
        except TimeoutError as e:
            elapsed += perf_counter() - start
            status = str(e)
            break
        elapsed += perf_counter() - start
        if t in OBS or t == cfg.target:
            r["score"] = observe(t, x, True)
            for j, core in enumerate(x.tensors):
                arrays[f"r{len(times)}_{j}"] = core
            times.append(t)
        rows.append(r)
    if t != times[-1]:
        rows[-1]["score"] = observe(t, x, True)
        for j, core in enumerate(x.tensors):
            arrays[f"r{len(times)}_{j}"] = core
        times.append(t)
    arrays["times"] = times
    np.savez_compressed(OUT / (tag + ".npz"), **arrays)
    scored = [r["score"] for r in rows if "score" in r]
    stages = [a for r in rows for a in r.get("stages", [])]
    header = dict(
        s,
        tag=tag,
        reached=t,
        status=status,
        evolution_seconds=elapsed,
        steps=len(rows) - 2,
        peak_lower=max(a["lower"] for a in scored),
        peak_upper=max(a["upper"] for a in scored),
        endpoint_lower=scored[-1]["lower"],
        endpoint_upper=scored[-1]["upper"],
        observer_seconds=sum(a["observer_seconds"] for a in scored),
        matvecs=sum(a["matvecs"] for a in stages),
        tangent_bond=max(a["tangent_bond"] for a in stages),
        source_bond=max(a["source_bond"] for a in stages),
        max_dimension=max(a["dimension"] for a in stages),
    )
    with gzip.open(dest, "wt") as f:
        json.dump(
            dict(
                config=asdict(cfg),
                parent=parent,
                reset_warm_at=s["reached"],
                summary=header,
                rows=rows,
            ),
            f,
            allow_nan=False,
        )
    print(header, flush=True)


if __name__ == "__main__":
    run()
