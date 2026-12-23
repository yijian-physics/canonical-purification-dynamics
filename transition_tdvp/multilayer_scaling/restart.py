"""Offline single-channel restarts. Run after production workers, before removing snapshots."""

import csv
from unittest.mock import patch

import numpy as np

from ..rank_controlled_siip.reference import basis
from . import compact, config, driven, worker

CASES = {
    "s11c-5": range(1, 26),
    "r11c": (1, 6, 8, 18, 25),
    "r9d": (1, 2, 5, 6, 8),
    "r11d": (2, 6, 10),
}
TOL = 1e-10
norm = np.linalg.norm


def target(obs):
    """Exact basis expansion of the reference array, with both physical parities."""
    x = obs.root
    for _ in range(obs.m):
        x = np.tensordot(x, basis._inverse.T, axes=(0, 0))
    bits = np.arange(2 ** (obs.n - 1))
    physical = bits ^ (bits << 1)
    out = np.zeros((1 << obs.n, 1 << obs.n), complex)
    out[np.ix_(physical, physical)] = driven._unpair(x, obs.n - 1)
    return out


def cosine(x, y):
    a, b = norm(x), norm(y)
    if min(a, b) < 2e-6:
        return None
    return float(np.vdot(x, y).real / (a * b))


def siip(y, j, q, goal):
    """Observe inputs to the first correction, with no changes to any returned value."""
    solver = worker.solver
    force = solver.ranked.Runner.force
    capture = {}

    def record(run, trial, target=None):
        if not run.info["details"]:
            capture["seed"] = [a.copy() for a in trial.tensors]
            capture["trim"] = [a.copy() for a in target.tensors]
        return force(run, trial, target)

    op = worker.support(j)
    end, flip = worker.driver.exposure(q)
    assert not flip
    with patch.object(solver.ranked.Runner, "force", record):
        path, info = solver.expose(y, op, end, policy=solver.Policy(orbit=False))
    assert (
        info["status"] == "complete" and info["backend"] == "midpoint" and not info["orbit_allowed"]
    )
    z = path[-1][1]
    check = solver.check(capture["trim"], op, worker.driver.probability(end))
    seed = capture["seed"]
    corrected_local = check(z)
    assert abs(corrected_local - info["local_checks"][-1]) < 1e-10
    stats = dict(
        seed_error=norm(driven.matrix(seed) - goal),
        seed_local=check(seed),
        corrected_local=corrected_local,
        trim_shift=info["pre_cuts"][-1]["shift"],
        trimmed_rank=info["pre_cuts"][-1]["pre_rank"],
        corrections=len(info["corrections"]),
        retries=len(info["attempts"]),
        rank_retries=info["rank_retries"],
        max_res=info["max_res"],
    )
    return z, stats


def cold(y, j, q, method, goal):
    if method == "siip":
        return siip(y, j, q, goal)
    state = worker.convert(y, config.read(worker.POLICY)["new"])
    state.channel(j, 3, worker.kraus(q))
    return state.y.tensors, dict(width=state.history[-1]["width"])


def rows(key, selected):
    job = config.JOBS[key]
    n, q = job["n"], job["q"]
    obs = compact.Observer(n, job["v"], job["t"])
    logs = {m: config.read(config.rawlog(key, m))["calls"] for m in config.METHODS}
    prior = {}
    for event in config.events(job):
        k, j = event["k"], event["j"]
        if k > max(selected):
            return
        if k not in selected:
            obs.step(j, q)
            continue
        exported = obs.export(TOL)
        digest = worker.digest(exported)
        before = target(obs)
        radius_in = obs.radius
        input_err = norm(driven.matrix(exported) - before)
        assert input_err < 1.1 * TOL
        obs.step(j, q)
        goal = target(obs)
        for m in config.METHODS:
            log = logs[m][k - 1]
            prev = worker.load(config.snap(key, m, k - 1))
            after = worker.load(config.snap(key, m, k))
            assert worker.digest(prev) == log["input"] and worker.digest(after) == log["output"]
            fresh, stats = cold(exported, j, q, m, goal)
            assert worker.digest(exported) == digest
            one = driven.matrix(fresh) - goal
            carry = driven.matrix(after) - goal
            delta = carry - one
            prior_error = driven.matrix(prev) - before
            row = dict(
                key=key,
                method=m,
                n=n,
                q=q,
                k=k,
                layer=event["layer"],
                index=event["index"],
                j=j,
                input_gap=input_err,
                input_radius=radius_in,
                output_radius=obs.radius,
                input_bond=max(worker.bonds(exported)),
                output_bond=max(worker.bonds(fresh)),
                propagated_before=norm(prior_error),
                propagated=norm(carry),
                fresh=norm(one),
                difference=norm(delta),
                cos_difference=cosine(one, delta),
                cos_prior=cosine(one, prior_error),
                **stats,
            )
            assert abs(obs.score(fresh)[0] - row["fresh"]) < 2e-6
            assert abs(obs.score(after)[0] - row["propagated"]) < 2e-6
            if (m, j) in prior and prior[m, j][0] + n // 2 == k:
                row["cos_layer"] = cosine(one, prior[m, j][1])
            if k + n // 2 in selected:
                prior[m, j] = k, one
            if m == "siip" and key == "s11c-5":
                replay, info = siip(prev, j, q, goal)
                row["replay_gap"] = norm(driven.matrix(replay) - driven.matrix(after))
                assert row["replay_gap"] < 1e-8
                row.update({"live_" + field: value for field, value in info.items()})
            yield row


def main():
    worker.initialize()
    results = []
    for key, selected in CASES.items():
        for row in rows(key, selected):
            print(key, row["method"], row["k"], row["fresh"], row["propagated"], flush=True)
            results.append(row)
            dest = config.OUT / "restart.csv"
            pending = dest.with_suffix(".tmp")
            fields = list(dict.fromkeys(k for r in results for k in r))
            with pending.open("w", newline="") as f:
                table = csv.DictWriter(f, fields, lineterminator="\n")
                table.writeheader()
                table.writerows(results)
            pending.replace(dest)
    assert len(results) == sum(map(len, CASES.values())) * 2


if __name__ == "__main__":
    main()
