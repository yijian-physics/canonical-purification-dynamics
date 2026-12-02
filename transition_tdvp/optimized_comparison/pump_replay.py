"""Rerun a selected practical attempt from its archived parameters into a new file."""

import argparse, gzip, json
from dataclasses import replace
from .pump import Settings
from .pump_runs import OUT, execute

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("--budget", type=float)
    a = p.parse_args()
    with gzip.open(OUT / (a.case + ".json.gz"), "rt") as s:
        archive = json.load(s)
    c = Settings(**archive["settings"])
    c = replace(c, group=c.group + "_replay", budget=a.budget or c.budget)
    execute(c, resume=(archive.get("parent") or {}).get("case"))
