"""Replay selected production grids directly through the unmodified research-branch drivers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from .. import benchmarks, continuous, continuous_controls, swssb_relaxation

SOURCE = Path(__file__).resolve().parents[1] / "results"
RESULTS = Path(__file__).resolve().parent / "results"


def select():
    for group in ("swssb_relaxation", "swssb_relaxation_controls", "swssb_size",
                  "swssb_size_controls", "onset", "continuous", "continuous_controls", "auxiliary_spin"):
        for line in (SOURCE / (group + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            if group.startswith("swssb_size") and (row["alpha"] != .44 or row["maxiter"] != 100):
                continue
            if group == "continuous" and row["chi"] != 16:
                continue
            if group == "onset" and row["model"] != "fermion":
                continue
            if group == "auxiliary_spin" and (row["n"],row["chi"],row["start"]) != (6,64,.02):
                continue
            yield group, row


def extract(group, row):
    if group.startswith("swssb_relaxation"):
        metrics = row["samples"][-1]
        flags = row["force_flags"]
    elif group == "continuous_controls":
        metrics = row["checkpoints"][-1]["endpoint"]
        flags = sum(s["force"]["status"] != "converged" for point in row["checkpoints"]
                    for s in point["stages"])
    elif group == "continuous":
        metrics = row["checkpoints"][-1]
        flags = sum(s != "converged" for point in row["checkpoints"] for s in point["force_status"])
    else:
        metrics = row
        flags = row["inner_flags"]
    return dict(cp_error=metrics["cp_error"], negative_norm=metrics.get("negative_root_norm", metrics.get("root_negative_norm")),
                cmi_error_max=metrics["cmi_error_max"], even_weight=metrics.get("observed", {}).get("even_weight"),
                force_flags=flags)


def replay(item):
    group, row = item
    if group.startswith("swssb_relaxation"):
        new = swssb_relaxation.run(tuple(row[k] for k in ("alpha","method","chi","steps")))
    elif group == "continuous":
        new = continuous.trajectory(row["model"], row["method"], row["chi"], row["steps"])
    elif group == "continuous_controls":
        new = continuous_controls.control((row["maxiter"],row["rtol"]))
    else:
        keys = ("method","n","chi","start","stop","steps","rtol","maxiter","witness_steps","alpha","precondition","bridge")
        new = benchmarks.run_case(row["model"], **{k:row[k] for k in keys})
    original, observed = extract(group, row), extract(group, new)
    delta = {k:observed[k]-v for k,v in original.items() if v is not None}
    keys = ("model","alpha","method","chi","n","steps","start","stop","dt","seed_time","rtol","maxiter","bridge")
    return dict(grid=group, **{k:row[k] for k in keys if k in row}, original=original, replay=observed, difference=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=RESULTS / "original_replay.jsonl")
    opts=parser.parse_args()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(opts.workers) as pool, opts.out.open("w") as f:
        for result in pool.map(replay, select()):
            f.write(json.dumps(result,allow_nan=False)+"\n")
            f.flush()


if __name__ == "__main__":
    main()
