"""Run a numerical S-II-P path using only the current physical root."""

import argparse
from dataclasses import asdict, is_dataclass
import importlib
import json
from pathlib import Path
import numpy as np
from .adaptive import Config, evolve
from .solver import SolverConfig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("ring", "pump", "spin"))
    p.add_argument("--sites", type=int, default=4)
    p.add_argument("--time", type=float, default=0.02)
    p.add_argument("--rate", type=float, help="ring alpha or coherent onsite gamma")
    p.add_argument("--adapter", type=json.loads, default={})
    p.add_argument("--control", type=json.loads, default={})
    p.add_argument("--solver", type=json.loads, default={})
    p.add_argument("--save-root", type=Path)
    a = p.parse_args(argv)
    try:
        for d in (a.adapter, a.control, a.solver):
            if not isinstance(d, dict):
                raise ValueError("JSON options must be objects")
        module = importlib.import_module("." + a.model, __package__)
        model_options = dict(a.adapter, n=a.sites)
        if a.rate is not None:
            model_options["alpha" if a.model == "ring" else "gamma"] = a.rate
        model = module.Adapter(**model_options)
        options = dict(opening=0.0 if a.model == "ring" else 1e-5)
        options.update(a.control)
        options["solver"] = SolverConfig(**a.solver)
        cfg = Config(**options)
    except (TypeError, ValueError) as exc:
        p.error(str(exc))
    accepted = rejected = 0
    reason = ""
    seconds = 0.0
    peak_bond = 0
    x = model.initial()
    t = 0.0
    try:
        for t, x, row in evolve(model, a.time, cfg):
            seconds = row["seconds"]
            peak_bond = max(peak_bond, model.bond(x))
            if row["accepted"]:
                accepted += int(t > 0)
            else:
                rejected += 1
            reason = row.get("reason", row["kind"])
    except (ArithmeticError, ValueError, MemoryError) as exc:
        reason = str(exc)
    complete = t == a.time
    record = dict(
        model=a.model,
        parameters=asdict(model) if is_dataclass(model) else vars(model),
        control=asdict(cfg),
        reached=t,
        horizon=a.time,
        complete=complete,
        accepted=accepted,
        rejected=rejected,
        peak_bond=peak_bond,
        seconds=seconds,
        reason="" if complete else reason,
        accuracy="local embedded estimate; global signed accuracy requires independent validation",
    )
    print(json.dumps(record, allow_nan=False, default=lambda z: z.item()))
    if a.save_root:
        cores = x.a if a.model == "ring" else x.tensors
        data = {f"site_{j}": v for j, v in enumerate(cores)}
        if a.model == "ring":
            for j, v in enumerate(x.q):
                data[f"charge_{j}"] = v
        data.update(t=t, model=a.model, n=a.sites)
        np.savez_compressed(a.save_root, **data)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
