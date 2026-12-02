"""Check independently scored journals and compare complete trajectories at fixed error."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent / "results"


def read(path):
    if path.suffix == ".json":
        # These two replays refine the independent score without changing the dynamics.
        with gzip.open(path.with_name("window_n16.json.gz"), "rt") as f:
            d = json.load(f)
        replay = json.loads(path.read_text())
        summary = dict(replay.get("summary", replay))
        summary["observer_seconds"] += summary.get("reused_T4_observer_seconds", 0.0)
        summary["gamma"] = d["model"]["gamma"]
        d.update(summary=summary, rows=replay.get("rows", replay.get("records")))
    else:
        with gzip.open(path, "rt") as f:
            d = json.load(f)
    s = d["summary"]
    rows = d["records"] if "records" in d else d["rows"]
    ac = [r for r in rows if r["accepted"]]
    clock = [r["t"] for r in ac]
    if (
        clock[0] != 0
        or not all(x < y for x, y in zip(clock, clock[1:]))
        or clock[-1] != s["reached"]
    ):
        raise ValueError(f"invalid accepted clock in {path}")
    if "scores" in d:
        assert clock == [q["t"] for q in d["scores"]]
        low = high = [q["signed"] for q in d["scores"]]
        model = "ring"
    elif "signed_error" in ac[0]:
        low = high = [r["signed_error"] for r in ac]
        model = "cluster"
    else:
        low = [r["score"]["lower"] for r in ac]
        high = [r["score"]["upper"] for r in ac]
        model = (
            "spin"
            if path.parent.name == "spin"
            else "pump_mixed"
            if path.name.startswith("mixed_pump_")
            else "pump"
        )
    assert (
        np.isfinite(high).all()
        and np.all(np.array(high) >= np.array(low))
        and min(low) >= 0
    )
    peak = max(high)
    old = next(s[k] for k in ("peak", "peak_upper", "upper") if k in s)
    assert np.isclose(old, peak, rtol=1e-12, atol=1e-14), path
    stages = [
        stage for r in rows for stage in r.get("stages", []) if not stage.get("reused")
    ]
    assert sum(z["matvecs"] for z in stages) == s["matvecs"], path
    horizon = s.get("T", s.get("horizon"))
    target = 0.01
    complete = clock[-1] == horizon
    result = (
        "pass"
        if complete and peak <= target
        else "miss"
        if max(low) > target
        else "unresolved"
        if complete
        else "incomplete"
    )
    methods = d.get("adapter", {})
    algorithm = s.get(
        "solver", methods.get("method", "gmres" if d.get("baseline") else "minres")
    )
    return dict(
        case=str(path.relative_to(OUT)),
        model=model,
        rate=s.get(
            "alpha",
            s.get("gamma", methods.get("gamma", 1.0) if model == "pump" else ""),
        ),
        sites=s.get("n", s.get("sites")),
        horizon=horizon,
        reached=clock[-1],
        target=target,
        result=result,
        complete=complete,
        peak_lower=max(low),
        peak_upper=peak,
        terminal_upper=high[-1],
        accepted_points=len(ac),
        cap=d["config"]["max_cap"],
        iterations=d["config"]["solver"]["iterations"],
        rtol=d["config"]["solver"]["rtol"],
        solver=algorithm,
        forces=len(stages),
        above_rtol=sum(not z["converged"] for z in stages),
        matvecs=s["matvecs"],
        evolution_seconds=s.get("evolution_seconds", s.get("seconds")),
        observer_seconds=s.get(
            "observer_seconds", s.get("score_seconds", s.get("scoring_seconds"))
        ),
    )


def main():
    paths = list(OUT.rglob("*.json.gz"))
    paths.extend(
        OUT / "spin" / name
        for name in ("full_path_refined.json", "full_path_T8.json")
        if (OUT / "spin" / name).exists()
    )
    rows = [read(p) for p in sorted(paths)]
    with (OUT / "trajectories.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        json.dumps(
            dict(
                journals=len(rows),
                accepted_points=sum(r["accepted_points"] for r in rows),
                completed=sum(r["complete"] for r in rows),
                passing=sum(r["result"] == "pass" for r in rows),
            )
        )
    )


if __name__ == "__main__":
    main()
