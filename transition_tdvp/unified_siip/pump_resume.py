"""Continue an autonomous pump root with its physical square-root clock and a cold force restart."""

import argparse
from dataclasses import asdict, replace
import gzip
import json
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import tn
from .adaptive import evolve
from .pump_study import OUT, observe, stored_case


def extend(tag, seconds=180.0, until=None):
    with gzip.open(OUT / f"pump_{tag}.json.gz", "rt") as stream:
        data = json.load(stream)
    old = data["summary"]
    start = old["reached"]
    if old["complete"] and until is None:
        raise ValueError("source already reached its requested horizon")
    adapter, config, horizon = stored_case(tag)
    horizon = horizon if until is None else float(until)
    if horizon <= start:
        raise ValueError("continuation horizon must follow saved state")
    packed = np.load(OUT / f"pump_{tag}.npz")
    index = list(packed["times"]).index(start)
    root = tn.MPS(adapter.n, max_bond=config.max_cap)
    root.tensors = [packed[f"x{index}_{j}"] for j in range(adapter.n)]
    root.center = adapter.n - 1
    last = next(row for row in reversed(data["rows"]) if row["accepted"])
    config = replace(config, cap=last["cap"], step=last["h"], seconds=seconds)
    state = iter(
        evolve(
            adapter,
            horizon,
            config,
            initial=root,
            start_time=start,
            checkpoints=[t for t in (2.0, 4.0, 8.0) if start < t < horizon],
        )
    )
    cost = references = 0.0
    continued = []
    saved = {
        float(t): [packed[f"x{k}_{j}"] for j in range(adapter.n)]
        for k, t in enumerate(packed["times"])
    }
    while True:
        tick = perf_counter()
        try:
            t, x, receipt = next(state)
        except StopIteration:
            break
        cost += perf_counter() - tick
        if receipt["kind"] in ("initial", "restart"):
            continue
        row = dict(
            receipt,
            t=t,
            bond=adapter.bond(x),
            seconds=old["evolution_seconds"] + receipt["seconds"],
        )
        if row["accepted"]:
            tick = perf_counter()
            row["score"] = observe(x, t, adapter.gamma)
            references += perf_counter() - tick
            last_x = x
        continued.append(row)
    if not any(row["accepted"] for row in continued):
        raise RuntimeError("continuation accepted no states")
    rows = data["rows"] + continued
    accepted = [row for row in rows if row["accepted"]]
    peak = max(accepted, key=lambda row: row["score"]["upper"])
    end = accepted[-1]["t"]
    summary = dict(
        old,
        case=f"extended_{tag}",
        T=horizon,
        reached=end,
        complete=end == horizon,
        status=continued[-1].get("reason", continued[-1]["kind"])
        if continued[-1].get("stopped")
        else "complete",
        steps=len(accepted) - 1,
        rejected=len(rows) - len(accepted),
        peak_bond=max(row["bond"] for row in accepted),
        peak_lower=max(row["score"]["lower"] for row in accepted),
        peak_upper=peak["score"]["upper"],
        peak_time=peak["t"],
        terminal_upper=accepted[-1]["score"]["upper"],
        evolution_seconds=old["evolution_seconds"] + cost,
        reference_seconds=old["reference_seconds"] + references,
    )
    data.update(
        summary=summary,
        rows=rows,
        continuation=dict(
            source=tag,
            from_time=start,
            cold_force_restart=True,
            integration_clock="sqrt physical time",
            config=asdict(config),
        ),
    )
    destination = OUT / f"pump_extended_{tag}.json.gz"
    pending = destination.with_suffix(".tmp")
    with gzip.open(pending, "wt") as stream:
        json.dump(data, stream, allow_nan=False, default=lambda v: v.item())
    pending.replace(destination)
    saved[end] = [a.copy() for a in last_x.tensors]
    arrays = dict(times=np.array(sorted(saved)), n=adapter.n)
    for k, t in enumerate(sorted(saved)):
        for j, a in enumerate(saved[t]):
            arrays[f"x{k}_{j}"] = a
    np.savez_compressed(OUT / f"pump_extended_{tag}.npz", **arrays)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--until", type=float)
    args = parser.parse_args()
    extend(args.tag, args.seconds, args.until)
