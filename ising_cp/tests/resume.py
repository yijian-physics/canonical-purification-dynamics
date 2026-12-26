"""Compare a mid-pass-boundary restart with an uninterrupted run."""

import os, tempfile, sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["AXIS"] = "Z"


def main():
    with tempfile.TemporaryDirectory() as td:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solver"))
        os.chdir(td)
        os.environ["ROOTS"] = td
        from series import series, load, dist
        import restart

        cfg = (32, 24, 2.1, "e", [(48, "2211"), (45, "2211")])
        file = Path(td) / "snapshot.npz"
        saved = restart.save_progress

        def snapshot(path, signature, step, error, a, labs):
            if step == 5:
                saved(path, signature, step, error, a, labs)

        restart.save_progress = snapshot
        series(*cfg, name="base", checkpoint=file)
        restart.save_progress = saved
        series(*cfg, name="resumed", resume=file)
        err = dist(load("base45n32b24"), load("resumed45n32b24"))
        print("full-state distance after resuming from pass 5", err)
        assert err < 1.0e-8


if __name__ == "__main__":
    main()
