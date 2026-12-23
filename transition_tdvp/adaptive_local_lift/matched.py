"""Alternating solver comparison with the same early horizon and no changes to ranked."""

from pathlib import Path
import sys, subprocess

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    if sys.argv[1] == "ranked":
        sys.path.insert(0, str(Path.cwd()))
        sys.path.insert(1, str(HERE / "ranked_runs"))
        import early

        early.schedule = lambda n: ([0.0, 0.001, 0.01], [0.001, 0.01])
        early.run(17, Path(sys.argv[2]))
    else:
        base = Path(sys.argv[1]).resolve()
        for rep in range(3):
            arms = ["4-6-32", "4-6-8", "new", "ranked"]
            for a in arms if rep != 1 else reversed(arms):
                tag = f"17_{rep}_{a}"
                if a == "ranked":
                    cmd = [
                        sys.executable,
                        "-Bu",
                        str(Path(__file__).resolve()),
                        a,
                        str(HERE / "data/series" / tag),
                    ]
                else:
                    cmd = [
                        sys.executable,
                        "-Bu",
                        "-m",
                        "transition_tdvp.adaptive_local_lift.replay",
                        "17",
                        ".5",
                        a,
                        "--end",
                        ".01",
                        "--tag",
                        tag,
                        "--group",
                        "series",
                    ]
                subprocess.run(cmd, check=True, cwd=base if a == "ranked" else HERE.parents[1])
