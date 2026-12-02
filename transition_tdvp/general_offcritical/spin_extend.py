"""Check a fresh N16 T8 trajectory against the independently bounded T4 roots."""

import gzip
import json
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..offcritical_siip.spin_score import score
from ..unified_siip.adaptive import Config, evolve
from .solver import SolverConfig
from .spin import Adapter
from .spin_study import OUT


def run():
    original = json.load(gzip.open(OUT / "window_n16.json.gz", "rt"))
    previous = json.loads((OUT / "full_path_refined.json").read_text())
    if not previous["passed"] or previous["T"] != 4:
        raise ValueError("need the independently bounded T4 prefix")
    prefix = {
        r["t"]: (i, r["score"])
        for i, r in enumerate(previous["records"])
        if "reference" in r
    }
    settings = dict(original["config"])
    settings["seconds"] = 200.0
    settings["solver"] = SolverConfig(**settings["solver"])
    cfg = Config(**settings)
    model = Adapter(**original["model"])
    rows = []
    checking = 0.0
    iterator = iter(
        evolve(model, 8.0, cfg, checkpoints=[0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0])
    )
    with np.load(OUT / "full_path_window_states.npz") as saved:
        for t, x, r in iterator:
            row = dict(r, t=t)
            if row["accepted"]:
                tick = perf_counter()
                ordinary = score(x, t, model.gamma, dense_limit=10)
                row["score"] = dict(lower=ordinary["lower"], upper=ordinary["upper"])
                row["ordinary"] = ordinary
                if ordinary["upper"] > 0.01 and t in prefix:
                    i, interval = prefix[t]
                    y = tn.MPS(16, max_bond=6)
                    y.center = 15
                    y.tensors = [saved[f"row{i}_core{j}"] for j in range(16)]
                    gap = float(tn.distance(x, y))
                    row["prefix_transfer"] = dict(
                        row=i, distance=gap, original_interval=interval
                    )
                    row["score"]["lower"] = max(
                        ordinary["lower"], interval["lower"] - gap
                    )
                    row["score"]["upper"] = min(
                        ordinary["upper"], interval["upper"] + gap
                    )
                checking += perf_counter() - tick
            rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    fresh = [s for r in rows for s in r["stages"] if not s.get("reused")]
    peak = max(r["score"]["upper"] for r in accepted)
    transfers = [r["prefix_transfer"] for r in accepted if "prefix_transfer" in r]
    summary = dict(
        source="full_path_refined.json",
        n=16,
        gamma=model.gamma,
        T=8.0,
        reached=accepted[-1]["t"],
        complete=accepted[-1]["t"] == 8.0,
        passed=bool(accepted[-1]["t"] == 8.0 and peak <= 0.01),
        peak_upper=peak,
        peak_lower=max(r["score"]["lower"] for r in accepted),
        terminal_upper=accepted[-1]["score"]["upper"],
        accepted_receipts=len(accepted),
        peak_bond=max(r["bond"] for r in accepted),
        steps=len(accepted) - 1,
        transferred=len(transfers),
        max_transfer_distance=max((z["distance"] for z in transfers), default=0.0),
        fresh_forces=len(fresh),
        converged=sum(s["converged"] for s in fresh),
        matvecs=sum(s["matvecs"] for s in fresh),
        evolution_seconds=rows[-1]["seconds"],
        observer_seconds=checking,
        reused_T4_observer_seconds=previous["observer_seconds"],
    )
    print(summary, flush=True)
    (OUT / "full_path_T8.json").write_text(
        json.dumps(
            dict(summary=summary, rows=rows),
            default=lambda v: v.item(),
            allow_nan=False,
        )
        + "\n"
    )
    np.savez_compressed(
        OUT / "full_path_T8_terminal.npz",
        t=accepted[-1]["t"],
        **{f"core{j}": a for j, a in enumerate(x.tensors)},
    )
    return summary


if __name__ == "__main__":
    run()
