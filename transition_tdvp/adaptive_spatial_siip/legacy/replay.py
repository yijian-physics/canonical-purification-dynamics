"""Fresh compatibility suite against the reviewed spatial branch."""

import importlib.util
import os
from pathlib import Path
import sys

BASE = "b0d71d2048ab69ac10ef679a0f288f54547a2491"
HERE = Path(__file__).resolve().parent


def fresh(event, info):
    if event == "open" and isinstance(info[0], str):
        name = os.path.abspath(info[0])
        if "/dynamical_markov/legacy/" in name and name.endswith((".json", ".csv")):
            raise RuntimeError("old regression data accessed during replay")


def main():
    sys.addaudithook(fresh)
    # Load the harness as a script so it imports the numerical modules from
    # the requested checkout even when the baseline is in another directory.
    if "transition_tdvp" in sys.modules:
        raise RuntimeError("run this script by pathname, without -m")
    filename = HERE.parents[1] / "dynamical_markov" / "legacy" / "replay.py"
    spec = importlib.util.spec_from_file_location("compatibility", filename)
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    suite.BASE = BASE
    suite.HERE = HERE
    suite.main()


if __name__ == "__main__":
    main()
