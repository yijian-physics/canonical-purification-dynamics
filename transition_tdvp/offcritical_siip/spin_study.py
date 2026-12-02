"""Matched physical-site S-II-P trajectories for onsite-dephased S120."""

import argparse, csv, gzip, json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import numpy as np
from .spin import Config, trajectory, OBS
from .spin_score import score

OUT = Path(__file__).with_name("results") / "spin"


def cases():
    out = {}
    base = Config(
        cap=4,
        work=8,
        window=3,
        factor_cap=6,
        iterations=12,
        rk=1,
        mesh=1.45,
        target=8.0,
        budget=180,
        excitation_until=0.04,
        trust=0.2,
    )
    for n in (4, 6, 8, 16, 32, 64):
        for rate in (0.0, 1.0):
            tag = f"fixed_n{n}_g{int(rate)}"
            out[tag] = replace(base, n=n, gamma=rate)
    for n in (4, 6, 8, 10, 12, 16):
        for rate in (0.0, 1.0):
            for mesh in (1.45, 0.85):
                tag = f"resolved_n{n}_g{int(rate)}_m{mesh}"
                out[tag] = replace(
                    base,
                    n=n,
                    cap=6,
                    work=12,
                    iterations=40,
                    rk=2,
                    mesh=mesh,
                    opening=2**-10,
                    window=3,
                    factor_cap=8,
                    excitation_until=0,
                    trust=0,
                    gamma=rate,
                    budget=200,
                )
    for n in (4, 6, 8):
        for mesh in (1.0, 0.7):
            out[f"accurate_n{n}_m{mesh}"] = replace(
                base,
                n=n,
                cap=8,
                work=16,
                iterations=52,
                rk=4,
                mesh=mesh,
                opening=2**-10,
                window=4,
                factor_cap=10,
                excitation_until=0,
                trust=0,
                gamma=1.0,
                budget=220,
            )
    for mesh in (1.0, 0.70):
        out[f"resolved8_n10_m{mesh}"] = replace(
            out["resolved_n10_g1_m0.85"],
            cap=8,
            work=16,
            window=4,
            factor_cap=10,
            iterations=48,
            mesh=mesh,
        )
    for n in (16, 32, 64):
        out[f"oriented_n{n}"] = replace(base, n=n, orient=True)
    return out


def run(tag):
    c = cases()[tag]
    OUT.mkdir(parents=True, exist_ok=True)
    iterator = trajectory(c)
    evolution = 0.0
    checks = 0.0
    rows = []
    status = "complete"
    for _ in range(10000):
        tic = perf_counter()
        try:
            t, x, receipt = next(iterator)
        except StopIteration:
            break
        except (ArithmeticError, TimeoutError, ValueError, np.linalg.LinAlgError) as e:
            status = str(e)
            break
        evolution += perf_counter() - tic
        tic = perf_counter()
        observation = t in OBS or t in (0, c.opening, c.target)
        z = score(x, t, c.gamma, rank=observation)
        checks += perf_counter() - tic
        stages = receipt.get("stages", [])
        rows.append(
            dict(
                t=t,
                bond=x.bond_dimension(),
                kind=receipt["kind"],
                score=z,
                stages=stages,
                seconds=evolution,
                check_seconds=checks,
                orientation_flipped=receipt.get("balance", {}).get(
                    "orientation_flipped", False
                ),
            )
        )
    stages = [s for r in rows for s in r["stages"]]
    peak = max(rows, key=lambda r: r["score"]["upper"])
    s = dict(
        case=tag,
        n=c.n,
        gamma=c.gamma,
        cap=c.cap,
        work=c.work,
        mesh=c.mesh,
        T=c.target,
        reached=rows[-1]["t"],
        complete=status == "complete" and rows[-1]["t"] == c.target,
        status=status,
        steps=len(rows) - 1,
        force_calls=len(stages),
        matvecs=sum(z["matvecs"] for z in stages),
        peak_coordinates=max((z["dimension"] for z in stages), default=0),
        peak_lower=max(z["score"]["lower"] for z in rows),
        peak_upper=peak["score"]["upper"],
        peak_upper_time=peak["t"],
        terminal_lower=rows[-1]["score"]["lower"],
        terminal_upper=rows[-1]["score"]["upper"],
        seconds=evolution,
        scoring_seconds=checks,
    )
    with gzip.open(OUT / (tag + ".json.gz"), "wt") as f:
        json.dump(dict(summary=s, config=asdict(c), rows=rows), f, allow_nan=False)
    print(
        tag,
        s["reached"],
        s["peak_lower"],
        s["peak_upper"],
        round(evolution, 1),
        flush=True,
    )


def aggregate():
    rows = []
    points = []
    for f in sorted(OUT.glob("*.json.gz")):
        q = json.load(gzip.open(f, "rt"))
        rows.append(q["summary"])
        for z in q["rows"]:
            if z["t"] in OBS or z["t"] == q["summary"]["reached"]:
                points.append(
                    dict(
                        case=q["summary"]["case"],
                        n=q["config"]["n"],
                        gamma=q["config"]["gamma"],
                        t=z["t"],
                        bond=z["bond"],
                        **z["score"],
                    )
                )
    for filename, data in [("summary", rows), ("checkpoints", points)]:
        with (OUT / (filename + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=list(dict.fromkeys(k for r in data for k in r)),
                lineterminator="\n",
            )
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="*")
    p.add_argument("--aggregate", action="store_true")
    a = p.parse_args()
    for tag in a.cases:
        run(tag)
    if a.aggregate:
        aggregate()
