"""Compare signed trajectories at identical sizes, rates and physical observation times."""

import csv
import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BASE = HERE.parent / "compact_siip" / "results"
TARGET = 0.01
MARKS = (0.0, 0.01, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def scores(data):
    if "scores" in data:
        rows = data["scores"]
    elif "points" in data:
        rows = data["points"]
    else:
        rows = [r for r in data["rows"] if r.get("accepted", True)]
    out = []
    for row in rows:
        r = row.get("score", row)
        if "upper" in r:
            lo, hi = r["lower"], r["upper"]
        else:
            hi = lo = r["signed"] if "signed" in r else r["signed_error"]
        out.append((row["t"], lo, hi))
    a = np.asarray(out, float)
    if (
        a[0, 0] != 0
        or np.any(np.diff(a[:, 0]) <= 0)
        or not np.isfinite(a).all()
        or np.any(a[:, 1] < 0)
        or np.any(a[:, 2] < a[:, 1])
    ):
        raise ValueError("invalid observation times or signed errors")
    return a


def shared(a, b):
    """Pair actual clocks to double precision, with no interpolation."""
    result = []
    for t, lo, hi in a:
        j = np.searchsorted(b[:, 0], t)
        choices = range(max(0, j - 1), min(j + 1, len(b)))
        idx = min(choices, key=lambda i: abs(b[i, 0] - t))
        if abs(b[idx, 0] - t) <= 3e-13 * max(1, t):
            result.append((t, lo, hi, b[idx, 1], b[idx, 2]))
    return np.array(result)


def siip_file(model, n, rate):
    if model == "spin":
        stem = f"opening_budget_n{n}_g{rate:g}_extra2"
    elif model == "pump":
        if rate == 1:
            stem = f"pump_g1_n{n}_replay"
        elif n == 8:
            stem = "pump_g0_n8_common"
        else:
            stem = f"pump_g0_n{n}_positive"
    else:
        paths = sorted(
            BASE.glob(f"ring_n{n}_a{rate:g}_t8_*_c20_i96_r1e-05_a0.0008.json.gz")
        )
        if paths:
            return paths[-1]
        paths = sorted(BASE.glob(f"ring_n{n}_a{rate:g}_t8_compact_c20_*.json.gz"))
        if paths:
            return paths[0]
        stem = ""
    path = BASE / (stem + ".json.gz")
    return path if path.exists() else OUT / f"siip_{model}_n{n}_r{rate:g}.json.gz"


@lru_cache(maxsize=None)
def baseline(path):
    j = read(path)
    return j["summary"], j.get("config", {}), scores(j)


def comparison(path):
    data = read(path)
    s = data["summary"]
    model, n = s["model"], s["n"]
    rate = s["alpha"] if model == "ring" else s["gamma"]
    active = s["active"]
    region = s["region"] if model == "ring" else s["fit"]
    feed = s.get(
        "marginals",
        s.get("provider", "physical" if s.get("physical_cache") else "incoming"),
    )
    if model == "pump" and feed == "root":
        feed = "incoming"
    a = scores(data)
    base = siip_file(model, n, rate)
    bs, bc, b = baseline(base)
    base_rate = bs.get("rate", bs.get("alpha" if model == "ring" else "gamma"))
    if bs["n"] != n or bs.get("model", model) != model or base_rate != rate:
        raise ValueError(f"mismatched physical models: {path} versus {base}")
    pairs = shared(a, b)
    if (
        abs(a[-1, 0] - s["reached"]) > 1e-13
        or abs(a[:, 2].max() - s.get("peak_upper", s.get("peak", 0))) > 1e-10
    ):
        raise ValueError(f"published maximum or horizon mismatch: {path}")
    full = a[-1, 0] == 8.0
    if full:
        marks = (0.0, 0.0001, 0.001, *MARKS[1:]) if model == "pump" else MARKS
        if not all(min(abs(pairs[:, 0] - t)) < 3e-13 for t in marks):
            raise ValueError(f"missing shared required time in {path} versus {base}")
    return dict(
        model=model,
        n=n,
        rate=rate,
        lift=path.name,
        siip=base.name,
        active_width=active,
        fit_width=region,
        windows=(
            "local" if region < n else "global data" if active < n else "global gate"
        ),
        data_source=feed,
        physical_cache_buffer=s.get("buffer"),
        parity_restricted=s.get("parity", False),
        lift_cap=s["cap"],
        siip_cap=bc.get("cap", bs.get("cap")),
        reached=a[-1, 0],
        lift_mesh=len(a),
        siip_mesh=len(b),
        shared_mesh=len(pairs),
        lift_status="miss"
        if max(a[:, 1]) > TARGET
        else "pass"
        if full and max(a[:, 2]) <= TARGET
        else "incomplete"
        if not full
        else "unresolved",
        lift_peak_lower=max(a[:, 1]),
        lift_peak_upper=max(a[:, 2]),
        siip_peak_upper=max(b[:, 2]),
        common_lift_peak_lower=max(pairs[:, 1]),
        common_lift_peak_upper=max(pairs[:, 2]),
        common_siip_peak_upper=max(pairs[:, 4]),
        lift_terminal_upper=a[-1, 2],
        siip_reached=b[-1, 0],
        siip_terminal_upper=b[-1, 2],
        common_terminal_time=pairs[-1, 0],
        common_siip_terminal_upper=pairs[-1, 4],
        lift_worst_t=a[np.argmax(a[:, 2]), 0],
        lift_first_miss=next((t for t, lo, _ in a if lo > TARGET), None),
        lift_gates=s["gates"],
        siip_actions=bs.get("actions", bs.get("matvecs")),
        lift_peak_bond=s["peak_bond"],
        lift_cpu_s=s.get("evolution_cpu_s", s.get("cpu_s")),
        lift_wall_s=s["evolution_s"],
        lift_observer_s=s["observer_s"],
        siip_wall_s=bs.get(
            "evolution_s", bs.get("evolution_seconds", bs.get("seconds"))
        ),
        lift_evolution_rss_mib=s.get("evolution_rss_mib"),
        lift_process_rss_mib=s.get(
            "rss_mib", s.get("combined_rss_mib", s.get("process_rss_mib"))
        ),
    )


def main():
    paths = sorted(
        p for prefix in ("pump", "ring", "spin") for p in OUT.glob(f"{prefix}_*.json*")
    )
    rows = [comparison(p) for p in paths]
    with (OUT / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"{len(rows)} paired trajectories; {sum(r['reached'] == 8 for r in rows)} reached time 8"
    )


if __name__ == "__main__":
    main()
