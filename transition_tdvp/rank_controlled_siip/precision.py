"""Second observation of every accepted stress state and fixed-cap calibration."""

from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from . import reference
from .reference import sharper, basis
from ..scaling_adaptive_siip import prefix as ref
from ..scaling_adaptive_siip.cross import folder
from ..adaptive_spatial_siip.crossing import save

HERE = Path(__file__).parent
DATA = HERE / "precision_data"


def load(path, record, n):
    with np.load(path) as data:
        t = float(data["t"])
        y = [data[f"arr_{j}"] for j in range(n)]
    assert t == float(record["t"]) and record["digest"] == ref.digest([(t, y)])
    return t, y


def measure(out, arm, n):
    cap = arm.isdigit()
    if cap:
        path = out / "caps" / arm
        records = ref.read(path / "steps.csv")
        for f in ["steps.csv", "info.csv"]:
            target = DATA / arm / f
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes((path / f).read_bytes())
    else:
        path = out / ("cache-" + arm) / f"scaling-stress-candidate-{n}"
        records = ref.read(folder(out / arm, f"stress_{n}_0.5") / "steps.csv.gz")
    rows = []
    for i, p in enumerate(records):
        t, y = load(path / (f"y{i}.npz" if cap else f"a_{i}.npz"), p, n)
        tick = perf_counter()
        raw, radius = reference.score(y, t)
        method = reference.kind(n, t)
        before = raw + radius + ref.GUARD
        if n == 17 and 0.04 < t <= 0.2 and abs(raw - 0.01) <= radius + ref.GUARD:
            z, info = sharper.refine(t)
            raw = ref.chain_distance(y, basis.embed(z))
            radius = info["radius"]
            method = "weighted Taylor"
        if method in ["trajectory", "prefix"]:
            assert abs(raw - float(p["raw" if cap else "error"])) < 1e-8
        lower = max(0, raw - radius - ref.GUARD)
        upper = raw + radius + ref.GUARD
        rows.append(
            dict(
                arm=arm,
                n=n,
                i=i,
                t=t,
                rank=max(a.shape[-1] for a in y),
                digest=p["digest"],
                raw=raw,
                radius=radius,
                guard=ref.GUARD,
                upper=upper,
                lower=lower,
                status="pass" if upper < 0.01 else ("loss" if lower >= 0.01 else "uncertain"),
                method=method,
                first_upper=before,
                cost=perf_counter() - tick,
                **{
                    k: p.get(k, "")
                    for k in (
                        "elapsed_s",
                        "max_res",
                        "post_res",
                        "compression",
                        "iterations",
                        "retries",
                    )
                },
            )
        )
        print(arm, n, t, method, raw, radius, rows[-1]["status"], flush=True)
    save(DATA / f"{arm}_{n}.csv", rows)


def audit():
    for arm in ("8", "16", "base", "new"):
        for n in [17] if arm.isdigit() else [17, 33, 65]:
            ps = ref.read(
                (DATA / arm / "steps.csv")
                if arm.isdigit()
                else folder(HERE / arm, f"stress_{n}_0.5") / "steps.csv.gz"
            )
            rows = ref.read(DATA / f"{arm}_{n}.csv")
            assert len(ps) == len(rows) > 1
            for a, b in zip(ps, rows):
                assert a["digest"] == b["digest"] and float(a["t"]) == float(b["t"])
                assert b["arm"] == arm and int(b["n"]) == n and float(b["guard"]) == ref.GUARD
                e, d = map(float, (b["raw"], b["radius"]))
                assert min(e, d) >= 0 and abs(float(b["upper"]) - e - d - ref.GUARD) < 1e-14
                assert float(b["lower"]) == max(0, e - d - ref.GUARD)
                assert b["status"] == (
                    "pass"
                    if e + d + ref.GUARD < 0.01
                    else ("loss" if e - d - ref.GUARD >= 0.01 else "uncertain")
                )
                if b["method"] == "prefix":
                    assert d == ref.radius(n, float(a["t"]))
                if b["method"] == "trajectory":
                    assert d == reference.short.radius(n, float(a["t"]))
            print(arm, n, rows[-1]["t"], rows[-1]["status"])
    for r in ref.read(HERE / "reference/data/endpoints.csv"):
        a = ref.read(DATA / (r["cap"] + "_17.csv"))[int(r["i"])]
        assert r["digest"] == a["digest"] and r["outcome"] == a["status"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("rows", nargs="*")
    a = p.parse_args()
    if a.cache:
        for arm in a.rows or ["8", "16", "base", "new"]:
            for n in [17] if arm.isdigit() else [17, 33, 65]:
                measure(a.cache, arm, n)
    else:
        audit()
