"""Replay selected standalone spin runs, each in its own interpreter."""

import argparse
import csv
from pathlib import Path
import shlex
import subprocess
import sys


def jobs():
    with Path(__file__).with_name("jobs.csv").open() as file:
        for row in csv.DictReader(file):
            driver = row.pop("driver")
            assert driver in ("replay", "connected")
            command = [
                sys.executable,
                "-Bu",
                "-m",
                __package__ + "." + driver,
                row["n"],
                row["v"],
                row["arm"],
                "--end",
                row["end"],
                "--dt",
                row["dt"],
                "--group",
                row["group"],
            ]
            if row["tag"]:
                command.extend(["--tag", row["tag"]])
            for key in ("rotated", "dense"):
                if row[key] == "True":
                    command.append("--" + key)
            yield driver, row, command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", help="default is all groups in jobs.csv")
    parser.add_argument("--list", action="store_true", help="print commands without running")
    args = parser.parse_args()
    task_list = list(jobs())
    unknown = set(args.groups) - {row["group"] for _, row, _ in task_list}
    if unknown:
        parser.error("unknown groups " + ", ".join(sorted(unknown)))
    for _, row, command in task_list:
        if args.groups and row["group"] not in args.groups:
            continue
        print(shlex.join(command), flush=True)
        if not args.list:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
