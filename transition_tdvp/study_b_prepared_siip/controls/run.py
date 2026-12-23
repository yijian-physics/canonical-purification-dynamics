"""Time cold updates from an immutable in-memory input, then call the observer."""

import contextlib
import hashlib
import subprocess
import sys
from pathlib import Path
from time import perf_counter as now
from time import process_time
from unittest.mock import patch

import numpy as np

from ...adaptive_spatial_siip.bridge import _target
from ...compact_siip import ranked
from ...dynamical_markov.spatial_reference import chain_distance, chain_overlap
from ...interacting_scaling.probes import trial
from ...interacting_scaling.ranked import tune
from . import bank as b

LOGS = b.HERE / "records"
BUDGET = b.CONFIG["solver_seconds"]
OBSERVER = b.CONFIG["observer_seconds"]
SOLVER = b.HERE.parent / "solver.py"


def profile(a):
    return max(t.shape[-1] for t in a)


def size(a):
    return sum(t.nbytes for t in a)


def summary(s):
    # Preserve each raw scalar as well as force-level stats, including discarded attempts.
    result = {k: v for k, v in s.items() if isinstance(v, (str, float, bool, int, np.generic))}
    for k in ("details", "trial", "pre_cuts", "local_checks", "corrections"):
        if k in s:
            result[k] = s[k]
    return result


def timed(raw, n, j, arm):
    """All conversion and half assembly happen here. Loading is outside. Input copies are charged."""
    disabled = arm.endswith("-off")
    mode = arm.split("-")[0]
    if mode == "new":
        from .. import solver
    calls = []
    stock = ranked.expose

    def collect(*a, **kw):
        states, info = stock(*a, **kw)
        calls.append(info)
        return states, info

    begin, proc = now(), process_time()
    a = [x.copy() for x in raw * (n // len(raw))]
    assert len(a) == n
    op = {j: b.model.X.copy(), j + 1: b.model.X.copy()}
    assembly = now() - begin
    # Suppress the historical specialized backend without changing any projected solver.
    blocker = (
        patch.object(ranked.old, "orbit", return_value=None)
        if disabled
        else contextlib.nullcontext()
    )
    with blocker as blocked:
        if mode == "trial":
            with patch.object(ranked, "expose", collect):
                path, s = trial.expose(a, op, b.EXPOSURE, BUDGET - (now() - begin))
        elif mode == "new":
            policy = solver.Policy(orbit=not disabled)
            firewall = (
                patch.object(solver, "orbit", side_effect=AssertionError("forbidden orbit"))
                if disabled
                else contextlib.nullcontext()
            )
            with firewall:
                path, s = solver.expose(
                    a, op, b.EXPOSURE, policy=policy, seconds=BUDGET - (now() - begin)
                )
            calls.extend(s.get("attempts", []))
            calls.append(s)
        elif mode == "tuned":
            path, s = tune.expose(
                a, op, b.EXPOSURE, policy=tune.policy(), seconds=BUDGET - (now() - begin)
            )
            calls.append(s)
        else:
            assert mode in ("stock", "relaxed")
            cfg = (
                ranked.Policy(
                    newton=4, rtol=0.00025, tol=0.0003, newton_tol=0.0003, inexact=0.000005
                )
                if mode == "relaxed"
                else ranked.Policy()
            )
            path, s = collect(a, op, b.EXPOSURE, policy=cfg, seconds=BUDGET - (now() - begin))
    wall, cpu = now() - begin, process_time() - proc
    rss = b.rss()
    assert not disabled or "orbit" not in s["backend"]
    if blocked is not None and mode != "new":
        assert blocked.call_count >= 1
    return path, dict(
        arm=arm,
        seconds=wall,
        cpu=cpu,
        assembly=assembly,
        rss=rss,
        backend=s["backend"],
        status=s["status"],
        disabled=disabled,
        orbit_blocks=blocked.call_count if blocked else 0,
        calls=[summary(x) for x in calls],
        redo=bool(s.get("redo")),
        out=profile(path[-1][1]),
        storage=size(path[-1][1]),
    )


def dense(y):
    n = len(y)
    assert n <= 11
    z = y[0]
    for a in y[1:]:
        z = z.reshape(-1, len(a)) @ a.reshape(len(a), -1)
    return (
        z.reshape((2,) * (2 * n))
        .transpose(list(range(0, 2 * n, 2)) + list(range(1, 2 * n, 2)))
        .reshape(2**n, 2**n)
    )


def density_error(y, a, q, row):
    if row["n"] > 11:
        return {}
    if row["half"]:
        a = np.kron(a, a)
    mask = 3 << (len(a).bit_length() - row["j"] - 3)
    m = b.flip(a, mask)
    rho = (1 - b.PROB) * a + b.PROB * m
    z = dense(y)
    if q is not None:
        out = np.kron(np.eye(64), q)
        rho = out @ rho @ out.conj().T
    defect = b.norm(z @ z - rho)
    return dict(density=defect, relative=defect / (b.PROB * b.norm(m - a)))


def observe(key, path, row):
    begin, proc = now(), process_time()
    spec = next(t for t in b.names() if t[0] == key)
    raw, x, a, q, meta = b.compile_one(*spec[1:])
    # Only compare physical amplitudes here. The exact tensor digest is verified at load and after solve.
    assert chain_distance(raw, path[0][1][: len(raw)]) < 1e-9
    h = row["half"]
    if h:
        exact, r = b.amplitude(x, h)
    else:
        m = b.flip(a, 3 << 3)
    trace = []
    for u, y in path:
        p = -0.5 * np.expm1(-2 * u)
        if h:
            target = _target(exact, u)
            # Includes both half TT conversions and the size of the weighted sum.
            radius = (2 + r) * r * (np.sqrt(1 - p) + np.sqrt(p))
        else:
            z = x if u == 0 else b.ref.root((1 - p) * a + p * m)
            target, radius = b.amplitude(z, 7)
            if q is not None:
                target, gap = b.embed(target, q)
                radius += gap
        error = chain_distance(y, target)
        drift = abs(np.sqrt(chain_overlap(y, y).real) - 1)
        skew = chain_distance(y, [v[:, [0, 2, 1, 3], :].conj() for v in y])
        trace.append(
            dict(
                u=u,
                p=p,
                error=error,
                radius=radius,
                upper=error + radius + row["guard"],
                rank=profile(y),
                drift=drift,
                skew=skew,
            )
        )
    assert trace[0]["u"] == 0 and trace[0]["upper"] < 0.01
    assert all(s["u"] < t["u"] for s, t in zip(trace, trace[1:]))
    bad = next((s["u"] for s in trace if s["upper"] >= 0.01), None)
    last = path[-1]
    extra = density_error(last[1], a, q, row) if last[0] == b.EXPOSURE else {}
    return dict(
        trace=trace,
        peak=max(s["upper"] for s in trace),
        first_fail=bad,
        observer=now() - begin,
        observer_cpu=process_time() - proc,
        total_rss=b.rss(),
        **extra,
    )


def job(key, arm, out):
    b.initialize()
    start, c = now(), process_time()
    raw, row = b.read(key)
    record = dict(
        key=key,
        arm=arm,
        load=now() - start,
        load_cpu=process_time() - c,
        digest=row["digest"],
        load_rss=b.rss(),
    )
    if arm.startswith("new"):
        record["solver_sha"] = hashlib.sha256(SOLVER.read_bytes()).hexdigest()
    path, data = timed(raw, row["n"], row["j"], arm)
    assert b.digest(raw) == record["digest"]
    record.update(data)
    record.update(observe(key, path, row))
    record["passed"] = bool(
        data["status"] == "complete"
        and record["seconds"] < BUDGET
        and record["observer"] < OBSERVER
        and record["peak"] < 0.01
        and path[-1][0] == b.EXPOSURE
    )
    b.write(out, record)
    print(
        out.stem,
        data["backend"],
        data["status"],
        round(data["seconds"], 4),
        round(record["peak"], 7),
        round(data["rss"], 2),
        record["passed"],
        flush=True,
    )


def jobs():
    for key, mode, h, seed, d in b.names():
        if mode == "bridge":
            roles = b.CONFIG["bridge"]["methods"] + (["tuned-off"] if h < 9 else [])
        elif mode == "legacy":
            roles = b.EXTRA["legacy_exterior"]["methods"]
        elif mode == "strong":
            roles = b.CONFIG["strong"]["method"]
        else:
            roles = b.CONFIG["exterior"]["method"]
            if seed == 120215 and d == 8:
                roles = roles + ["trial", "relaxed"]
        for arm in roles:
            yield key, arm


def schedule(keys):
    LOGS.mkdir(exist_ok=True)
    for key, arm in jobs():
        label = key + "_" + arm
        if keys and not any(
            label.startswith(k)
            or (k == "prior" and not arm.startswith("new"))
            or (k == "new" and arm.startswith("new"))
            for k in keys
        ):
            continue
        out = LOGS / (label + ".json")
        if out.exists():
            continue
        tick = now()
        result = subprocess.run(
            [sys.executable, "-Bu", "-m", __spec__.name, "worker", key, arm, str(out)]
        )
        if result.returncode == 77:
            b.write(
                out,
                dict(key=key, arm=arm, status="memory", passed=False, wall_process=now() - tick),
            )
        else:
            result.check_returncode()


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        job(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        schedule(sys.argv[1:])
