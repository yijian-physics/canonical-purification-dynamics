"""Recompute grades from physical output tensors and timing summaries from the cold logs."""

import argparse, csv, gzip, io, json
from pathlib import Path
from statistics import median
import numpy as np
from . import run as r
from .physical import (
    HERE,
    N,
    JS,
    CASES,
    GUARD,
    check_inputs,
    decode,
    read,
    load_input,
    measure,
    trajectory,
    ref,
    start,
    probability,
    sha,
)


def close(a, b, tol=1.0e-11):
    assert abs(a - b) < tol, (a, b)


def channel_check(j, p):
    # Compare every matrix unit on the span, including complex coherences.
    K = r.kraus(p)
    lift = sum(np.kron(a, a.conj()) for a in K)
    x = r.support(j)
    assert set(x) == {j, j + 2}
    u, det = r.driver.exposure(p)
    assert not det
    if p == 0.5:
        assert u == 20 and r.driver.probability(u) == 0.5
    h = r.driver.probability(u)
    U = np.kron(np.kron(x[j], np.eye(2)), x[j + 2])
    target = np.eye(8)[np.arange(8) ^ 5]
    np.testing.assert_array_equal(U, target)
    close(h, p, 1e-15)
    exact = (1 - p) * np.eye(64) + p * np.kron(target, target)
    complement = (1 - h) * np.eye(64) + h * np.kron(U, U.conj())
    assert np.linalg.norm(exact - lift) < 1e-14
    assert np.linalg.norm(lift - complement) < 1e-14
    return u


def validate_observations(case, geoms):
    v, t = CASES[case]
    assert len(geoms) == 4
    for w in (3, 4, 5, 6):
        values = [row[str(w)] for row in geoms]
        for j, g in zip(JS, values):
            assert g["width"] == w and g["left"] == start(9, j, 3, w)
            close(g["loss"], g["before"] - g["after"])
            close(g["loss"], g["gain"])
            assert min(g["loss"], g["before"], g["after"]) >= -1.0e-10
        if w in (4, 6):
            peak = max(g["loss"] for g in values)
            assert peak <= 1e-4 if t == 0.01 else peak >= 0.1
    assert [g["6"]["left"] for g in geoms] == [0, 1, 3, 3]


def entry(s, cores, target):
    # Avoid reusing run.score for the independent tensor check.
    x = r.matrix(cores)
    close(np.linalg.norm(x - target), s["raw"])
    close(s["radius"], 0.0)
    close(s["upper"], s["raw"] + GUARD)
    close(s["norm"], np.linalg.norm(x))
    close(s["norm"], 1.0, 1.0e-9)
    close(s["skew"], np.linalg.norm(x - x.conj().T))
    assert s["skew"] < 1.0e-9 and r.digest(cores) == s["hash"]
    assert s["bonds"] == [a.shape[-1] for a in cores[:-1]]


def trial(q, job, y0, y, targets, outputs, geoms):
    assert all(q[k] == v for k, v in job.items())
    assert q["thread_env"] == {s: "1" for s in r.THREADS}
    assert 0 < q["rss"] <= q["worker_rss"] < 2048
    assert q["common_load"] > 0 and q["observer"] > 0
    assert q["start_ns"] < q["end_ns"]
    assert q["completed"] == len(q["calls"]) == 4
    assert q["common"]["hash"] == r.digest(y0)
    assert q["converted"]["hash"] == r.digest(y)
    assert q["roundtrip"] < 1e-10
    close(q["roundtrip"], np.linalg.norm(r.matrix(y0) - r.matrix(y)))
    for f, x in (("common", y0), ("converted", y)):
        entry(q[f], x, targets[0])
        assert q[f]["upper"] < 0.01
    previous = q["converted"]["hash"]
    lift = job["method"] == "lift"
    _, t = CASES[job["case"]]
    p = probability(t)
    total = q["setup"]["wall"]
    cpu = q["setup"]["cpu"]
    assert total > 0 and cpu >= 0
    first = None
    memory = None
    for k, (j, m, output) in enumerate(zip(JS, q["calls"], outputs), 1):
        assert m["input"] == previous and m["mem_in"] == memory
        assert (m["k"], m["j"], m["p"]) == (k, j, p)
        u = channel_check(j, p)
        assert m["wall"] > 0 and m["cpu"] > 0 and m["rss"] <= q["rss"]
        total += m["wall"]
        cpu += m["cpu"]
        close(total, m["elapsed"])
        close(cpu, m["cpu_sum"])
        s = m["info"]
        if lift:
            assert m["backend"] == "Local" and 3 <= m["width"] <= 5 and s["retained"] <= 20
            geo = geoms[k - 1][str(m["width"])]
            assert m["left"] == s["left"] == geo["left"] and m["width"] == s["width"]
            assert s["rank"] == max(m["check"]["bonds"])
            l, w = m["left"], m["width"]
            assert max(m["check"]["bonds"][l : l + w - 1]) <= 32
            if s["feedback"]["accepted"]:
                assert memory and s["feedback"]["age"] == memory["age"] + 1
            memory = m["mem_out"]
        else:
            assert s["status"] == "complete" and m["backend"] == s["backend"] == "midpoint"
            assert not s["orbit_allowed"] and m["exposures"] == [0.0, u]
            assert all(z["backend"] == "midpoint" for z in s["attempts"])
        entry(m["check"], output, targets[k])
        previous = r.digest(output)
        assert previous == m["output"]
        if first is None and m["check"]["upper"] >= 0.01:
            first = k
        assert m["diagnostic"] == (first is not None and first < k)
    close(total, q["wall"])
    close(cpu, q["cpu"])
    assert 0 < total <= r.LIMIT
    assert (q["end_ns"] - q["start_ns"]) * 1e-9 >= total + q["common_load"] + q["observer"] - 1e-6
    assert first == q["first_failure"] and q["passed"] == (first is None)


def tables(folder=HERE, save=False):
    folder = Path(folder)
    lock = read(folder / "manifest.json")
    expected = r.manifest()
    for k in (
        "base",
        "n",
        "order",
        "cases",
        "lift",
        "siip",
        "base_sha256",
        "inputs",
        "grade",
        "threads",
        "pairs",
        "jobs",
    ):
        assert lock[k] == json.loads(json.dumps(expected[k])), k
    geometry = read(HERE / "geometry.json")
    checks = read(HERE / "independent.json")
    check_inputs()
    assert r.REPEATS >= 3
    logs = {}
    pids = set()
    prev = 0
    for job in r.schedule():
        q = read(folder / "logs" / (job["name"] + ".json"))
        assert q["start_ns"] >= prev and q["pid"] not in pids
        pids.add(q["pid"])
        prev = q["end_ns"]
        logs.setdefault((job["case"], job["method"]), []).append((q, job))
    assert len(list((folder / "logs").glob("*.json"))) == len(pids)
    maps = []
    summary = []
    for c, (v, t) in CASES.items():
        assert max(checks[c]["root_gaps"]) < GUARD and checks[c]["geometry_max"] < 1.0e-10
        validate_observations(c, geometry[c])
        targets = [ref.root(a) for a in trajectory(c)]
        y0 = load_input(c)
        rows = []
        for k, (j, g) in enumerate(zip(JS, geometry[c]), 1):
            row = dict(case=c, V=v, t=t, p=probability(t), k=k, j=j)
            for w in (4, 6):
                item = g[str(w)]
                for var in ("left", "before", "after", "loss", "gain"):
                    row[f"{var}{w}"] = item[var]
                row[f"large{w}"] = item["loss"] >= 0.1
            rows.append(row)
        for method in r.METHODS:
            trials = logs[c, method]
            first = trials[0][0]
            assert len(trials) == r.REPEATS
            y = r.convert(y0, read(r.POLICY)["new"]).y.tensors if method == "lift" else y0
            outputs = [
                decode(folder / "outputs" / f"{c}-{method}-{m['k']}.gz", m["check"]["bonds"])
                for m in first["calls"]
            ]
            for q, job in trials:
                trial(q, job, y0, y, targets, outputs, geometry[c])
            misses = first["first_failure"]
            assert all(q["first_failure"] == misses for q, _ in trials)
            for pos, (row, m) in enumerate(zip(rows, first["calls"])):
                check = m["check"]
                values = [q["calls"][pos]["elapsed"] for q, _ in trials]
                if method == "lift":
                    g = geometry[c][pos][str(m["width"])]
                    row.update(
                        {
                            "interval_" + s: g[s]
                            for s in ("left", "width", "before", "after", "loss", "gain")
                        }
                    )
                stats = dict(
                    error_pct=100 * check["raw"],
                    guarded_pct=100 * check["upper"],
                    bond=max(check["bonds"]),
                    wall_s=median(values),
                    wall_min_s=min(values),
                    wall_max_s=max(values),
                    cpu_s=median(q["calls"][pos]["cpu_sum"] for q, _ in trials),
                    rss_max_mib=max(q["calls"][pos]["rss"] for q, _ in trials),
                    first_miss=m["k"] == misses,
                    post_miss=m["diagnostic"],
                    prefix_pass=misses is None or m["k"] < misses,
                )
                row.update({method + "_" + k: v for k, v in stats.items()})
            err = [m["check"]["raw"] for m in first["calls"]]
            times = [q["wall"] for q, _ in trials]
            summary.append(
                dict(
                    case=c,
                    method=method,
                    passed=first["passed"],
                    first_miss=misses,
                    peak_pct=100 * max(err),
                    final_pct=100 * err[-1],
                    guarded_peak_pct=100 * (max(err) + GUARD),
                    initial_bond=max(first["common"]["bonds"]),
                    converted_bond=max(first["converted"]["bonds"]),
                    max_output_bond=max(max(m["check"]["bonds"]) for m in first["calls"]),
                    final_bond=max(first["calls"][-1]["check"]["bonds"]),
                    wall_s=median(times),
                    wall_min_s=min(times),
                    wall_max_s=max(times),
                    cpu_s=median(q["cpu"] for q, _ in trials),
                    rss_max_mib=max(q["rss"] for q, _ in trials),
                )
            )
        maps.extend(rows)
    archive = HERE.parent / "study_b_prepared_siip/runs/main/l9v0.5k6-projected.json.gz"
    old = json.loads(gzip.decompress(archive.read_bytes()))
    base = logs["d", "siip"][0][0]
    assert old["input"] == base["common"]["hash"] and len(old["records"]) == 5
    for m, a in zip(base["calls"], old["records"][1:]):
        assert m["j"] == a["j"]
        close(m["check"]["raw"], a["raw"], 1e-8)
    close(max(x["check"]["upper"] for x in base["calls"]), old["peak"], 1e-8)
    for name, items in (("per_map.csv", maps), ("summary.csv", summary)):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        path = folder / name
        if save:
            path.write_text(buf.getvalue())
        else:
            assert buf.getvalue() == path.read_text(), name
    print(
        "Checked",
        len(logs) * r.REPEATS,
        "cold runs,",
        len(maps),
        "physical maps, Study B peak",
        100 * old["peak"],
        "%",
    )
    return maps, summary


def recompute():
    old = read(HERE / "geometry.json")
    for c, items in measure().items():
        for g, h in zip(items, old[c]):
            for w in g:
                for k in g[w]:
                    close(g[w][k], h[w][k], 1e-10)


if __name__ == "__main__":
    r.initialize()
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--physical", action="store_true")
    parser.add_argument("--folder", type=Path, default=HERE)
    args = parser.parse_args()
    if args.physical:
        recompute()
    tables(args.folder, args.write)
