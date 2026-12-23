"""Replay archived jobs as fresh processes. Never write over measured evidence."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import driver, audit
from .driver import HERE


def check(name, key, arm, options, folder, verify):
    driver.initialize()
    p = HERE / "runs" / (name + ".json.gz")
    result = driver.run(key, arm, **options)
    if folder is not None:
        driver.save(folder / (name + ".json.gz"), result)
    print(
        name,
        result["status"],
        "seconds",
        round(result["wall"], 4),
        "high water MiB",
        round(result["rss"], 2),
        flush=True,
    )
    if verify or key.startswith("big"):
        current = audit.grade(p, result)[0]
        print("physical grade", current["status"], "upper", current["peak"], flush=True)
    if verify:
        before = audit.read(p)
        assert current["status"] == audit.grade(p)[0]["status"] == "pass"
        assert result["input"] == before["input"]
        assert len(result["records"]) == len(before["records"])
        differences = []
        for a, b in zip(before["records"], result["records"]):
            assert all(a[k] == b[k] for k in ("role", "j", "p", "u"))
            differences.append(abs(a["raw"] - b["raw"]))
        print("verified upper", current["peak"], "max change", max(differences), flush=True)
        assert max(differences) < 1.0e-8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="journal paths without runs/ or .json.gz")
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="require archived successful grade and identical input",
    )
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = json.loads((HERE / "jobs.json").read_text())
    if args.single:
        (name,) = args.paths
        check(name, *data[name], args.output, args.verify)
        return
    paths = list(args.paths)
    for group in args.group:
        if group == "paired":
            from .paired import jobs

            selected = [j[0] for j in jobs()]
        else:
            selected = [name for name in data if name.split("/")[0] == group]
        if not selected:
            parser.error("empty group " + group)
        paths.extend(selected)
    if not paths or any(name not in data for name in paths):
        parser.error("choose a group or exact job names from jobs.json")
    for name in paths:
        cmd = [sys.executable, "-Bu", "-m", __spec__.name, "--single", name]
        if args.verify:
            cmd.append("--verify")
        if args.output:
            cmd.extend(["--output", str(args.output)])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
