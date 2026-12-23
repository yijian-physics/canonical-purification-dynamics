"""Isolated matched comparisons and ablations. Run by filename."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "e2f5fbf0910aa9a1191bd1e251618ceca925cf43"
OUT = HERE / "trials_data"


def jobs():
    for i in range(3):
        for case in ("pair", "seven"):
            for arm in ("base", "new") if i % 2 == 0 else ("new", "base"):
                yield case, arm, i, {}
    for case in ("pair", "seven"):
        yield (
            case,
            "action",
            0,
            dict(rank_control=False, rank_aware=False, retry=False, fixed_track=False),
        )
        yield case, "rank", 0, dict(sweep=False, use_tiles=False)
    yield "seven", "strict", 0, dict(inexact=0.0)


def path(case, method, rep):
    return OUT / f"{case}_{method}_{rep}"


def digest(src):
    return hashlib.sha256(src.read_bytes()).hexdigest()


def run(job):
    case, method, rep, settings = job
    folder = path(case, method, rep)
    folder.mkdir(parents=True, exist_ok=False)
    root = Path.cwd()
    sys.path.insert(0, str(root))
    from transition_tdvp.adaptive_spatial_siip import crossing, transfer_runs as run
    from transition_tdvp.compact_siip import adaptive

    if method.startswith("base"):
        from transition_tdvp.compact_siip import scaling as alg

        assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == BASE
        assert not subprocess.check_output(["git", "status", "--porcelain"])
    else:
        from transition_tdvp.compact_siip import ranked as alg
    assert Path(alg.__file__).resolve().parents[2] == root
    policy = alg.Policy(**settings)
    assert all(os.environ[k] == "1" for k in run.THREADS)
    sys.addaudithook(run.ban_archives)
    if case in ("pair", "seeded"):
        from transition_tdvp.scaling_adaptive_siip import transfer

        record = transfer.measured(run, alg, run.grid()[int(case == "pair")], policy)
        (folder / "run.json.gz").write_bytes(
            gzip.compress(
                json.dumps(
                    record, default=run.encoding, allow_nan=False, separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )
        s = record["info"]
        print(
            case, method, rep, s["status"], s["total_s"], s["peak_upper"], s["rss_mib"], flush=True
        )
    else:
        n = 7 if case == "seven" else 5
        traces = []
        collect = crossing.collect

        def track(tag, stats, states, runtime, t, k, det, rows, logs):
            for i, x in enumerate(stats.get("details", ())):
                traces.append(dict(k=k, clock=t, force=i, **x))
            return collect(tag, stats, states, runtime, t, k, det, rows, logs)

        with (
            patch.multiple(adaptive, evolve=alg.evolve, expose=alg.expose),
            patch.object(crossing, "collect", track),
        ):
            crossing.candidate(
                n, 0.5, policy, "trial", rep, 1.2, 360 if n == 7 else 180, n == 5, 9.0, folder, 0
            )
        crossing.save(folder / "forces.csv.gz", traces)
    modules = [
        Path(m.__file__).resolve()
        for m in tuple(sys.modules.values())
        if getattr(m, "__file__", "") and str(m.__file__).endswith(".py")
    ]
    data = dict(
        base=BASE,
        job=job,
        policy=vars(policy),
        solver=alg.__name__,
        driver=digest(Path(__file__)),
        transfer=digest(root / "transition_tdvp/scaling_adaptive_siip/transfer.py"),
        files={str(p.relative_to(root)): digest(p) for p in modules if root in p.parents},
        rss=crossing.rss(),
    )
    (folder / "meta.json").write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--index", type=int)
    p.add_argument("--only", choices=("paired", "ablate"))
    args = p.parse_args()
    if args.index is not None:
        run(list(jobs())[args.index])
    else:
        for i, job in enumerate(jobs()):
            if args.only and (i < 12) != (args.only == "paired"):
                continue
            root = args.baseline if job[1].startswith("base") else ROOT
            assert root is not None
            subprocess.run(
                [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--index", str(i)],
                cwd=root,
                check=True,
            )
