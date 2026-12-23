"""Print dependency-ordered commands for all archived large-ring trajectories and scores."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import shlex

from .scaling_observer import OUT

PKG = "transition_tdvp.swssb_conditional"


def commands(work):
    out = []
    made = set()

    def cmd(module, *args):
        out.append(["python3", "-m", f"{PKG}.{module}", *args])

    def obj(file):
        return json.loads(file.read_text())

    def snapshot(name):
        if name not in made:
            raise ValueError(f"missing producer for snapshot set {name}")
        return work / name

    for file in sorted(OUT.glob("scaling_mc_n*.json")):
        j = obj(file)
        cmd(
            "scaling_observer",
            "--sizes",
            j["n"],
            "--rates",
            j["alpha"],
            "--preps",
            j["prep"],
            "--samples",
            j["samples"],
            "--time",
            max(map(float, j["hist"])),
        )
    for file in sorted(OUT.glob("scaling_n*.json")):
        j = obj(file)
        b = j["buffer"]
        widths = ",".join(map(str, b)) if isinstance(b, list) else str(b)
        args = [
            j["n"],
            j["alpha"],
            j["prep"],
            widths,
            j["cap"],
            j["dt"],
            "--time",
            j["horizon"],
            "--layout",
            j.get("layout", "folded"),
            "--seam-factor",
            j.get("seam_factor", 1),
        ]
        if "_stop" in file.name:
            args.append("--stop")
        if j.get("all_steps"):
            args.append("--all-steps")
        if j.get("snapshot_profile"):
            name = j["snapshot_profile"]
            made.add(name)
            args += ["--snapshots", work / name]
        cmd("scaling", *args)
    asym = [obj(f) for f in sorted(OUT.glob("asymmetric_scaling_*.json"))]
    for s in sorted(
        asym,
        key=lambda row: (
            bool(row.get("resume_root")),
            bool(row.get("verified_prefix")),
        ),
    ):
        name = s["snapshots"]
        stage = []
        if s.get("switch") is not None:
            stage = [
                "--switch",
                s["switch"],
                "--late-left",
                s["late_left"],
                "--late-right",
                s["late_right"],
                "--late-cap",
                s["late_cap"],
            ]
            if s.get("verified_prefix"):
                stage += ["--verify-prefix", snapshot(s["verified_prefix"])]
        if s.get("resume_root"):
            stage += [
                "--resume-root",
                snapshot(s["resume_root"]),
                "--resume-from",
                s["resume_from"],
            ]
        made.add(name)
        cmd(
            "asymmetric_scaling",
            work / name,
            "--n",
            s["n"],
            "--alpha",
            s["alpha"],
            "--prep",
            s["prep"],
            "--cap",
            s["cap"],
            "--left",
            s["left"],
            "--right",
            s["right"],
            "--dt",
            s["dt"],
            "--horizon",
            s["T"],
            "--layout",
            s["layout"],
            "--seam-factor",
            s["seam_factor"],
            *stage,
        )
    for file in sorted(OUT.glob("baseline_large_siip_*.json.gz")):
        with gzip.open(file, "rt") as stream:
            s = json.load(stream)["summary"]
        if s["alpha"] != 0.05:
            continue
        name = "conditional-ring-siip32-a005" + (
            f"-c{s['cap']}" if s["cap"] != 20 else ""
        )
        early = s["horizon"] <= 2
        if early:
            name = f"siip{s['n']}early-c{s['cap']}"
        made.add(name)
        cmd(
            "large_siip",
            s["n"],
            s["alpha"],
            s["cap"],
            "--horizon",
            s["horizon"],
            "--atol",
            s["atol"],
            "--seconds",
            s["seconds_budget"],
            "--iterations",
            s.get("iterations", 96),
            *(["--every"] if early else []),
            "--snapshots",
            work / name,
        )
    for file in sorted(OUT.glob("scaling_reference_*.json")):
        s = obj(file)
        args = [
            s["n"],
            s["alpha"],
            s["prep"],
            s["cap"],
            s["dt"],
            s["time"],
            snapshot(s["profile"]),
            "--samples",
            s["samples_per_source"]
            if "samples_per_source" in s
            else s["rows"][0]["samples"] // 2,
            "--layout",
            s.get("layout", "folded"),
        ]
        if s.get("grid_step") is not None:
            args += ["--grid-step", s["grid_step"]]
        if s.get("population_cache"):
            name = s["population_cache"]
            made.add(name)
            args += ["--save-populations", work / name]
        cmd("scaling_reference", *args)
    for file in sorted(OUT.glob("scaling_extension_*.json")):
        s = obj(file)
        name = s["destination"]
        cmd(
            "scaling_extend",
            snapshot(s["source"]),
            work / name,
            s["n"],
            s["alpha"],
            s["prep"],
            s["cap"],
            s["dt"],
            "--start",
            s["start"],
            "--horizon",
            s["horizon"],
            "--grid",
            s["grid"],
            "--validation",
            s["validation"],
        )
        made.add(name)
    for file in sorted(OUT.glob("scaling_score_*.json")):
        s = obj(file)
        args = [
            snapshot(s["root_profile"]),
            snapshot(s["reference"]),
            "--samples",
            s["samples_per_law"],
        ]
        if s.get("times"):
            args += ["--times", *s["times"]]
        if s.get("first_is_population"):
            args.append("--populations")
        if s.get("seed", 60511) != 60511:
            args += ["--seed", s["seed"]]
        cmd("scaling_fit_score", *args)
    for file in sorted(OUT.glob("staged_*_holdout.json")):
        s = obj(file)
        checks = s.get("rows") or [s]
        cmd(
            "scaling_fit_score",
            snapshot(s["root"]),
            snapshot(s["reference"]),
            "--samples",
            checks[0]["samples"] // 2,
            "--seed",
            s["seed"],
            "--times",
            *(r["t"] for r in checks),
            "--holdout",
            file.name,
        )
    for file in sorted(OUT.glob("scaling_sign_*.json")):
        s = obj(file)
        cmd(
            "scaling_sign",
            snapshot(s["profile"]),
            "--samples",
            s["samples"],
            *(["--times", *s["times"]] if s.get("times") else []),
        )
    refreshed = set()
    for file in sorted(OUT.glob("scaling_blocks_*.json")):
        s = obj(file)
        ref = obj(OUT / s["reference"])
        args = [
            ref["n"],
            ref["alpha"],
            ref["prep"],
            snapshot(s["trajectory"]),
            "--samples",
            ref["samples"],
        ]
        if s["reference"] not in refreshed:
            args.append("--refresh")
        refreshed.add(s["reference"])
        cmd("scaling_blocks", *args)
    for timing in (
        "scaling_early_cost_profiles.json",
        "scaling_prefix_cost_profiles.json",
    ):
        if (OUT / timing).exists():
            cmd("cost", "--profiles", timing, "--repeats", 3)
    if (OUT / "scaling_validation_n12.json").exists():
        cmd("scaling_validation")
    cmd("scaling_ledger")
    cmd("scaling_figure")
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--work",
        type=Path,
        required=True,
        help="directory for regenerated tensor snapshots",
    )
    args = p.parse_args()
    print(
        "set -eu\nexport OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1"
    )
    for argv in commands(args.work.absolute()):
        print(shlex.join(list(map(str, argv))))
