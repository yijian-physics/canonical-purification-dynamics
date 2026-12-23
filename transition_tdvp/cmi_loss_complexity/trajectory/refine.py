"""Supplementary physical adapter mesh, keeping both policies frozen."""

from unittest.mock import patch
from pathlib import Path
import argparse
import json
import subprocess
import sys

from . import campaign as sim
from .audit import read, near, verify, timing, upper, status

MESHES = (2, 4, 8, 16)
FOLDER = sim.ROOT / "sensitivity"


def driver():
    return sim.sha(Path(__file__).read_bytes())


def run(args):
    a = argparse.Namespace(
        cache=args.cache, case=args.case, arm="lift", method="prep", out=args.out / str(args.steps)
    )
    n, v = sim.CASES[a.case]
    mesh = sim.lift.grid
    dt = 1 / (v * args.steps)
    # Only the harness's grid builder sees the new physical step ceiling.
    with patch.object(sim.lift, "grid", lambda clocks, old: mesh(clocks, dt)):
        sim.job(a)
    a.method = "lift"
    sim.job(a)
    (a.out / f"{a.case}-lift" / "mesh.json").write_text(
        json.dumps(dict(steps=args.steps, ceiling=dt, adapter=driver())) + "\n"
    )


def audit(folder=FOLDER, original=sim.OUT):
    identity = sim.identity()
    result = []
    for case in (6, 7):
        n, v = sim.CASES[case]
        t = 1 / v
        for m in (1, *MESHES):
            path = (folder / str(m) if m > 1 else original) / f"{case}-lift"
            if m > 1:
                assert json.loads((path / "mesh.json").read_text()) == dict(
                    steps=m, ceiling=t / m, adapter=driver()
                )
            Arows = read(path / "steps.csv.gz")
            Prows = read(path / "lift.csv.gz")
            prep = read(path / "preparations.csv")
            for method, rows in [("prep", Arows), ("lift", Prows)]:
                info = json.loads((path / f"{method}.json").read_text())
                assert info["rss"] < 2048
                assert all(info[k] == x for k, x in identity.items())
                timing(rows, info)
                for row in rows:
                    verify(row, n)
            A = [s for s in Arows if s["phase"] == "A"]
            expected = [(0.0, "A", -1)]
            for time, h, anchor in sim.lift.grid([t], t / m):
                expected.extend((time, op.kind, k) for k, op in enumerate(sim.lift.strang(n, v, h)))
                expected.append((time, "A", -1))
            assert expected == [(float(s["t"]), s["op"], int(s["idx"])) for s in A]
            assert [float(s["p"]) for s in prep] == [0.0, 0.5]
            for e, P in zip(prep, Prows):
                p = float(e["p"])
                assert (
                    float(P["p"]) == p
                    and P["digest"] == e["digest"]
                    and float(P["conversion"]) < 1e-8
                )
                B = [s for s in Arows if s["phase"] == "B" and float(s["p"]) == p]
                assert B[-1]["layer_status"] == P["probe_status"] == "complete"
                near(e["input_error"], B[-1]["error"])
                assert len(B) == (1 if not p else 1 + n // 2)
                clock = [float(e["A"]), float(e["B"]), float(P["elapsed"])]
                assert all(s <= sim.DEADLINES[k] for k, s in zip("ABP", clock))
                peak = upper([*A, *B, P])
                Apre = upper([s for s in A if s["op"] != "A"])
                result.append(
                    dict(
                        n=n,
                        V=v,
                        t=t,
                        p=p,
                        steps=m,
                        A_split_peak=Apre,
                        A_unsplit_peak=upper([s for s in A if s["op"] == "A"]),
                        split_only=A[-1]["split"],
                        B_peak=upper(B),
                        input_error=e["input_error"],
                        probe_incremental=P["incremental"],
                        final=P["error"],
                        peak=peak,
                        status=status(peak),
                        loss4=P["loss4"],
                        best4=P["best4"],
                        fit=P["refit"],
                        A=clock[0],
                        B=clock[1],
                        probe=clock[2],
                        standalone=sum(clock),
                    )
                )
    assert len(result) == 20
    sim.save(folder / "scores.csv", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("--out", type=Path, default=FOLDER)
    p.add_argument("--case", type=int, choices=(6, 7))
    p.add_argument("--steps", type=int, choices=MESHES)
    a = p.parse_args()
    if a.case is not None:
        run(a)
    else:
        if a.cache:
            for i in (6, 7):
                for m in MESHES:
                    if not (a.out / str(m) / f"{i}-lift" / "mesh.json").exists():
                        subprocess.run(
                            [
                                sys.executable,
                                "-Bu",
                                "-m",
                                __package__ + ".refine",
                                str(a.cache / str(m)),
                                "--out",
                                str(a.out),
                                "--case",
                                str(i),
                                "--steps",
                                str(m),
                            ],
                            check=True,
                        )
        audit(a.out)
