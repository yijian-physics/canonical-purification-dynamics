"""Exercise both environment-storage modes on a fresh 32-site run."""

from pathlib import Path
import csv, tempfile, sys, json, subprocess, os, math


def test():
    here = Path(__file__).resolve().parents[1]
    with open(here / "reference/central.csv") as f:
        ref = next(x for x in csv.DictReader(f) if x["label"] == "h40n32b32")
    data = []
    env = dict(os.environ, LOWMEM="0")
    with tempfile.TemporaryDirectory() as t:
        for low in (False, True):
            path = Path(t) / ("low" if low else "full")
            cmd = [
                sys.executable,
                str(here / "solver/zsolve.py"),
                "--n",
                "32",
                "--cap",
                "32",
                "--p",
                ".4",
                "--rows",
                "256",
                "--out",
                str(path),
            ]
            if low:
                cmd.append("--lowmem")
            subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
            d = json.loads((path / "checks.json").read_text())
            assert (path / d["checkpoint"]).is_file()
            assert not d["diagnostic_warnings"], d
            assert abs(float(ref["T"]) - d["center_T"]) < 5e-4, d
            assert d["unprojected_row_test"]["tv"] < 0.01, d
            data.append(d)
        for field in [
            "center_T",
            "center_physical_ratio",
            "max_XX_relative_error",
            "window4max",
            "last_displacement",
        ]:
            print(field, data[0][field], data[1][field])
            assert math.isclose(data[0][field], data[1][field], rel_tol=1e-8, abs_tol=1e-9)


if __name__ == "__main__":
    test()
