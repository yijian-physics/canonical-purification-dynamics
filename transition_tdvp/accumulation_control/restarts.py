"""Offline cold-input probes and matched-input history ablations after production."""

import argparse
import csv
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from factor_tdvp.tangent_solver import matrix_to_mpo
from ..multilayer_scaling import compact, driven, restart as frozen
from ..multilayer_scaling.worker import digest, load, bonds, solver, initialize
from . import worker, design as d

norm = np.linalg.norm
CASES = {
    "s11c-5": tuple(range(1, 26)),
    "s11c-20": (1, 6, 11, 16, 61, 66, 71, 86, 91, 96),
    "r9d": (2, 6),
    "r11c": (8, 18),
    "z9d": (5, 6, 9, 10, 13, 14),
}
DEFAULT_SELECTION = {"s11c-5": CASES["s11c-5"], "s11c-20": CASES["s11c-20"], "r9d": (2,)}
EPS = 2e-6


def table(dest, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    fields = list(dict.fromkeys(name for row in rows for name in row))
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)


def reference(obs):
    if isinstance(obs, compact.Observer):
        return frozen.target(obs), obs.radius
    a = np.zeros((2**obs.n, 2**obs.n), complex)
    a[obs.ix] = obs.root
    return a, driven.ROOT_RADIUS


def probe(m, ctrl, y, event, goal):
    """Copy the predictor before the first correction of the last attempted solve."""
    op = worker.operation(event["j"], event["op"])
    capture = {}
    force = solver.ranked.Runner.force

    def record(run, trial, target=None):
        if not run.info["details"] and target is not None:
            capture["seed"] = [t.copy() for t in trial.tensors]
            capture["trim"] = [t.copy() for t in target.tensors]
        return force(run, trial, target)

    with patch.object(solver.ranked.Runner, "force", record):
        z, s, _ = worker.advance(m, ctrl, y, event, None)
    if z is None:
        return None, dict(status=s["status"])
    if m in ("lift", "local"):
        return z, dict(status="complete", width=s["width"], left=s["left"], discard=s["lost"])
    result = dict(
        status="complete",
        corrections=len(s.get("corrections", [])),
        retries=len(s.get("attempts", [])),
    )
    if s.get("pre_cuts"):
        result.update(
            trim_shift=s["pre_cuts"][-1]["shift"], trimmed_rank=s["pre_cuts"][-1]["pre_rank"]
        )
    if capture:
        check = solver.check(capture["trim"], op, event["q"])
        result.update(
            seed_error=goal.score(capture["seed"])[0],
            seed_local=check(capture["seed"]),
            corrected_local=check(z),
        )
    return z, result


def erased(ctrl, m, y, event):
    """Delete only messages in a copy of the live state, preserving the virtual frame."""
    if m not in ("lift", "local"):
        return None
    shadow = deepcopy(ctrl)
    shadow.memory = None
    if hasattr(shadow, "messages"):
        shadow.messages.clear()
    assert digest(shadow.y.tensors) == digest(y)
    z, s, _ = worker.advance(m, shadow, y, event, None)
    assert z is not None
    return z


def inner(y, z):
    env = np.ones((1, 1))
    for a, b in zip(y, z):
        left = (env @ b.reshape(len(b), -1)).reshape(-1, b.shape[-1])
        env = a.reshape(-1, a.shape[-1]).conj().T @ left
    return env[0, 0].real


class Vector:
    """Keep the orthogonal complement by physical TT contraction, including leaked sectors."""

    def __init__(self, obs, y):
        self.y = y
        if isinstance(obs, compact.Observer):
            self.x = compact.project(y)
            self.r = self.x - obs.root
            omitted = inner(y, y) - np.vdot(self.x, self.x).real
            assert omitted >= -1e-9
            self.size = np.sqrt(norm(self.r) ** 2 + max(0.0, omitted))
        else:
            self.x = None
            self.r = driven.matrix(y)
            self.r[obs.ix] -= obs.root
            self.size = norm(self.r)

    def dot(self, b):
        overlap = 0.0 if self.x is None else inner(self.y, b.y) - np.vdot(self.x, b.x).real
        return np.vdot(self.r, b.r).real + overlap

    def cos(self, b):
        return ratio(self.dot(b), self.size, b.size)


def ratio(dot, x, y):
    if min(x, y) < EPS:
        return None
    c = dot / (x * y)
    assert abs(c) < 1.01
    return float(np.clip(c, -1, 1))


def gap(a, b):
    from ..dynamical_markov.spatial_reference import chain_distance

    return float(chain_distance(a, b))


def run_case(key, methods, *, source=None, options=None):
    source = source or key
    options = options or {}
    j = d.JOBS[key]
    selected = CASES[key]
    is_driven = j["kind"] == "driven"
    obs = (driven if is_driven else compact).Observer(j["n"], j["v"], j["t"])
    states = {}
    ys = {}
    logs = {}
    rows = {}
    prior = {}
    for m in methods:
        logs[m] = d.read(d.raw(source, m))
        y = load(d.inputs(j))
        assert logs[m]["input"] == digest(y) and logs[m]["M"] == j["M"]
        states[m], ys[m] = worker.setup(y, m, j["M"], options)
        assert digest(ys[m]) == logs[m]["entered"]
        rows[m] = []
    for i, event in enumerate(d.schedule(j), 1):
        k = event["k"]
        side = event["j"]
        if k > max(selected):
            break
        tested = side >= 0 and k in selected
        if tested:
            if is_driven:
                before, rin = reference(obs)
                truth = matrix_to_mpo(before, j["n"]).tensors
                err = norm(driven.matrix(truth) - before)
            else:
                rin = obs.radius
                truth = obs.export(1.0e-8)
                err = obs.export_info["compact_cut"] + obs.export_info["physical_cut"]
            assert err < 1.1e-8
            before_hash = digest(truth)
            prev = {m: Vector(obs, ys[m]) for m in methods}
        if side < 0:
            obs.rotate()
        else:
            obs.step(side, event["q"])
        rout = driven.ROOT_RADIUS if is_driven else obs.radius
        for m in methods:
            y = ys[m]
            ctrl = states[m]
            log = logs[m]["calls"][i - 1]
            assert all(log[kk] == v for kk, v in event.items()) and digest(y) == log["input"]
            if not tested:
                if m in ("lift", "local"):
                    ys[m], _, _ = worker.advance(m, ctrl, y, event, None)
                else:
                    ys[m] = load(d.snapshot(source, m, i))
                assert digest(ys[m]) == log["output"]
                continue
            fresh_ctrl, x = worker.setup(truth, m, j["M"], options)
            z, cold = probe(m, fresh_ctrl, x, event, obs)
            assert digest(truth) == before_hash
            del fresh_ctrl, x
            after = load(d.snapshot(source, m, i))
            assert digest(after) == log["output"]
            carry = Vector(obs, after)
            nohist = erased(ctrl, m, y, event)
            ys[m], live = probe(m, ctrl, y, event, obs)
            assert ys[m] is not None and digest(ys[m]) == log["output"]
            row = dict(
                key=key,
                method=m,
                n=j["n"],
                q=event["q"],
                event=i,
                k=k,
                layer=event["layer"],
                index=event["index"],
                j=side,
                input_gap_bound=err,
                input_bond=max(bonds(truth)),
                live_input_bond=max(bonds(y)),
                input_radius=rin,
                output_radius=rout,
                input_hash=before_hash,
                production_hash=log["output"],
                propagated_before=prev[m].size,
                propagated=carry.size,
                production_bond=max(bonds(after)),
                **cold,
                **{"live_" + f: v for f, v in live.items()},
            )
            if nohist is not None:
                row.update(without_history=obs.score(nohist)[0], history_shift=gap(nohist, after))
            if z is not None:
                one = Vector(obs, z)
                delta = gap(z, after)
                cross = one.dot(carry) - one.size**2
                row.update(
                    fresh_hash=digest(z),
                    output_bond=max(bonds(z)),
                    fresh=one.size,
                    fresh_upper=one.size + rout + EPS,
                    difference=delta,
                    cos_difference=ratio(cross, one.size, delta),
                    cos_prior=one.cos(prev[m]),
                    cross_term=2 * cross,
                )
                assert abs(obs.score(z)[0] - one.size) < 2e-6
                assert abs(carry.size**2 - one.size**2 - delta**2 - 2 * cross) < 1e-10
                if (m, side) in prior and prior[m, side][0] + j["m"] == k:
                    row["cos_layer"] = one.cos(prior[m, side][1])
                if k + j["m"] in selected:
                    prior[m, side] = (k, one)
            rows[m].append(row)
            print(key, m, k, row.get("fresh"), row["propagated"], flush=True)
        if tested:
            for m in methods:
                d.save(out_path(source, m), rows[m])


def history_probe(key):
    """One state and one virtual frame, with and without the validly transported message."""
    job = d.JOBS["s11c-5"]
    raw = d.read(d.raw(key, "local"))
    assert raw["stop"] == "complete" and raw["opts"]["feedback"]
    obs = compact.Observer(job["n"], job["v"], job["t"])
    ctrl, y = worker.setup(load(d.inputs(job)), "local", job["M"], raw["opts"])
    for i, event in enumerate(d.schedule(job), 1):
        call = raw["calls"][i - 1]
        assert digest(y) == call["input"]
        obs.step(event["j"], event["q"])
        muted = erased(ctrl, "local", y, event)
        y, s, _ = worker.advance("local", ctrl, y, event, None)
        assert digest(y) == call["output"]
        f = s["feedback"]
        shift = gap(muted, y)
        if not f["accepted"]:
            assert shift < 1.0e-10
        yield dict(
            key=key,
            **event,
            age=f["age"],
            accepted=f["accepted"],
            reason=f["reason"],
            cos_feedback=f.get("cosine"),
            prior=f.get("prior"),
            damping=f.get("gain"),
            propagated=obs.score(y)[0],
            without_history=obs.score(muted)[0],
            history_shift=shift,
            production_hash=call["output"],
        )


def collect():
    rows = []
    for key in CASES:
        for m in d.ARMS:
            a = d.read(out_path(key, m))
            assert [v["k"] for v in a] == list(CASES[key])
            for r in a:
                assert r["key"] == key and r["method"] == m
            rows.extend(a)
    table(d.OUT / "restart.csv", rows)
    history = [r for k in ("probe-s11c-5-all", "probe-s11c-5-message") for r in history_probe(k)]
    table(d.OUT / "history.csv", history)
    print("Offline restarts", len(rows), "history probes", len(history))


def out_path(k, m):
    return d.TEMP / "restarts" / f"{k}-{m}.gz"


def verify():
    """Check identities from committed evidence. No checkpoints required."""

    def records(name):
        with (d.OUT / name).open() as f:
            return list(csv.DictReader(f))

    rows = records("restart.csv")
    hist = records("history.csv")
    expected = {(k, m, i) for k, indices in CASES.items() for i in indices for m in d.ARMS}
    assert len(rows) == len(expected)
    assert {(r["key"], r["method"], int(r["k"])) for r in rows} == expected
    controls = records("development/restart.csv")
    baseline = {(r["key"], r["method"], int(r["k"])): r for r in controls}
    assert len(controls) == len(baseline)
    assert set(baseline) == {
        (k, m, i)
        for k, indices in DEFAULT_SELECTION.items()
        for i in indices
        for m in ("lift", "siip")
    }
    assert len(hist) == 50
    assert {(r["key"], int(r["k"])) for r in hist} == {
        (job, i) for job in ("probe-s11c-5-all", "probe-s11c-5-message") for i in CASES["s11c-5"]
    }
    grades = {
        (r["run"], r["method"], int(r["event"])): float(r["raw"]) for r in records("per_map.csv")
    }
    ids = {}
    for row in rows:
        k, m, i = row["key"], row["method"], int(row["event"])
        assert row["input_hash"] == ids.setdefault((k, i), row["input_hash"])
        call = d.read(d.raw(k, m))["calls"][i - 1]
        assert row["production_hash"] == call["output"]
        e = float(row["propagated"])
        assert abs(e - grades[k, m, i]) < 2e-7
        old = baseline.get((k, m, int(row["k"])))
        if old is not None:
            assert abs(float(row["fresh"]) - float(old["fresh"])) < 2e-7
            assert abs(e - float(old["propagated"])) < 2e-7
        if row["status"] == "complete":
            f, b, c = map(float, [row["fresh"], row["difference"], row["cross_term"]])
            assert abs(e * e - f * f - b * b - c) < 1e-10
            assert abs(float(row["fresh_upper"]) - f - float(row["output_radius"]) - EPS) < 1e-12
            if row["cos_difference"]:
                assert abs(2 * f * b * float(row["cos_difference"]) - c) < 1e-10
    for row in hist:
        i = int(row["k"])
        call = d.read(d.raw(row["key"], "local"))["calls"][i - 1]
        assert row["production_hash"] == call["output"]
        feedback = call["info"]["feedback"]
        for key in ("age", "accepted", "reason"):
            assert row[key] == str(feedback[key])
        if row["accepted"] == "False":
            assert float(row["history_shift"]) < 1e-10
    print(
        f"Verified {len(rows)} offline error decompositions, {len(controls)} "
        f"repeated controls and {len(hist)} history checks"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--methods", nargs="+", default=d.ARMS)
    parser.add_argument("--keys", nargs="+", default=list(CASES))
    args = parser.parse_args()
    initialize()
    if args.verify:
        verify()
        return
    if args.baseline:
        table(
            d.OUT / "development/restart.csv",
            [r for k, sel in DEFAULT_SELECTION.items() for r in frozen.rows(k, sel)],
        )
        return
    if not args.collect:
        for k in args.keys:
            run_case(k, args.methods)
    if args.collect or (args.keys == list(CASES) and args.methods == d.ARMS):
        collect()


if __name__ == "__main__":
    main()
