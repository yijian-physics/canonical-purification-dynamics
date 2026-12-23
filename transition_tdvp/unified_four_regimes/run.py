"""Cold paired trajectories. All reference comparisons happen after the last solver call."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time
import os
import platform
import subprocess
import sys
import time
import numpy as np
import scipy

from ..interacting_scaling.regression.lift import convert
from ..interacting_scaling.policy import Local
from ..interacting_scaling.probes.observe import rss, initialize
from ..study_b_prepared_siip import driver, solver
from .physical import (
    HERE,
    N,
    CASES,
    JS,
    GUARD,
    TC,
    norm,
    matrix,
    probability,
    digest,
    read,
    write,
    load_input,
    trajectory,
    ref,
    encode,
    sha,
)

ROOT = HERE.parents[1]
POLICY = HERE.parent / "interacting_scaling/policies.json"
BASE = "2773b478e520921a130bcafce18ab8e98d2fb159"
REPEATS = 4
LIMIT = 360
METHODS = ("lift", "siip")
THREADS = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
X = np.array([[0.0, 1.0], [1.0, 0.0]])
FILES = (
    [
        "interacting_scaling/" + f
        for f in (
            "pilot.py",
            "policy.py",
            "policies.json",
            "regression/lift.py",
            "probes/observe.py",
            "probes/baths.csv",
        )
    ]
    + [
        "study_b_prepared_siip/" + f
        for f in (
            "driver.py",
            "solver.py",
            "bank/build.py",
            "bank/cores.py",
            "bank/index.json",
            "bank/cores/l9v0.5k6.gz",
            "runs/main/l9v0.5k6-projected.json.gz",
        )
    ]
    + [
        "dynamical_markov/model.py",
        "dynamical_markov/reference.py",
        "compact_siip/ranked.py",
        "compact_siip/rank_tail.py",
        "compact_siip/scaling.py",
        "compact_siip/adaptive.py",
        "compact_siip/sweep_action.py",
        "compact_siip/stream.py",
        "compact_siip/tiles.py",
        "general_offcritical/solver.py",
        "adaptive_local_lift/solver.py",
        "predictor_drift_lift/response.py",
        "pump_scaling/kernels.py",
        "adaptive_spatial_siip/crossing_reference.py",
        "interacting_scaling/physical/direct.py",
        "unified_four_regimes/physical.py",
        "unified_four_regimes/run.py",
        "unified_four_regimes/inputs.json",
    ]
)


def sources():
    files = ["transition_tdvp/" + f for f in FILES] + ["factor_tdvp/tangent_solver.py"]
    return {f: sha(ROOT / f) for f in files}


def schedule():
    for case in CASES:
        for pair in range(1, REPEATS + 1):
            for position, method in enumerate(METHODS if pair % 2 else METHODS[::-1], 1):
                yield dict(
                    case=case,
                    pair=pair,
                    position=position,
                    method=method,
                    name=f"{case}{pair}-{method}",
                )


def manifest():
    params = read(POLICY)["new"]
    return dict(
        base=BASE,
        n=N,
        order=JS,
        cases={k: dict(V=v, t=t, p=probability(t)) for k, (v, t) in CASES.items()},
        spin="open chain, vacuum, no screening",
        basis="site 0 most significant, MPO row * 2 + column",
        lift=dict(
            factory="interacting_scaling.regression.lift.convert",
            controller="interacting_scaling.policy.Local",
            settings=params,
            resolved={**params, "width": 5, "cap": 32, "adapt": True, "carry": True, "reg": 1.0e-8},
        ),
        siip=dict(
            controller="study_b_prepared_siip.solver.expose",
            settings=asdict(solver.Policy(orbit=False)),
        ),
        base_sha256=sources(),
        inputs=read(HERE / "inputs.json"),
        units=dict(
            time="s",
            peak_rss="MiB",
            loss="nats",
            raw="signed Frobenius distance",
            csv_error="percent",
        ),
        clocks="cold wall and process CPU, initialization in point one, physical MPO output at every map, excludes common preparation, I/O and observer",
        grade=dict(
            guard=GUARD, reference_radius=0.0, strict_upper=0.01, seconds=LIMIT, rss_mib=2048
        ),
        platform=platform.platform(),
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        threads={k: os.environ[k] for k in THREADS},
        pairs=REPEATS,
        jobs=list(schedule()),
    )


def kraus(p):
    return [np.sqrt(1.0 - p) * np.eye(8), np.sqrt(p) * np.kron(np.kron(X, np.eye(2)), X)]


def support(j):
    return {j: X, j + 2: X}


def timed(fn):
    t, c = perf_counter(), process_time()
    result = fn()
    return result, dict(wall=perf_counter() - t, cpu=process_time() - c, rss=rss())


def score(y, target):
    x = matrix(y)
    raw = float(norm(x - target))
    return dict(
        hash=digest(y),
        bonds=[a.shape[-1] for a in y[:-1]],
        raw=raw,
        radius=0.0,
        upper=raw + GUARD,
        norm=norm(x),
        skew=norm(x - x.conj().T),
    )


def memory(controller):
    if controller is None or controller.memory is None:
        return None
    l, w, x, age = controller.memory
    return dict(left=l, width=w, age=age, hash=digest([x]))


def measure(job, out):
    key = job["case"]
    lift = job["method"] == "lift"
    init = time.time_ns()
    load = perf_counter()
    options = read(POLICY)["new"]
    common = load_input(key)
    before = digest(common)
    y = [q.copy() for q in common]
    assert before == digest(y)
    loading = perf_counter() - load
    p = probability(CASES[key][1])
    state, setup = timed(lambda: convert(y, options) if lift else solver.Policy(orbit=False))
    controller = state if lift else None
    if lift:
        assert type(state) is Local and (state.width, state.p.cap, state.m) == (5, 32, 20)
        assert (state.adapt, state.carry, state.reg, state.p.cut, state.eps, state.small) == (
            True,
            True,
            1.0e-8,
            3.0e-5,
            3.0e-5,
            4.0e-5,
        )
        y = state.y.tensors
    entered = y
    calls = []
    submitted = []
    wall, cpu = setup["wall"], setup["cpu"]
    for k, j in enumerate(JS, 1):
        previous = digest(controller.y.tensors if lift else y)
        assert previous == digest(y)
        mem = memory(controller)

        def advance():
            if lift:
                controller.channel(j, 3, kraus(p))
                return controller.y.tensors, controller.history[-1], None
            u, det = driver.exposure(p)
            assert not det
            path, info = solver.expose(
                y, support(j), u, policy=state, seconds=max(0.0, LIMIT - wall)
            )
            return (path[-1][1] if info["status"] == "complete" else None), info, path

        (z, info, path), period = timed(advance)
        wall += period["wall"]
        cpu += period["cpu"]
        m = dict(
            k=k,
            j=j,
            p=p,
            input=previous,
            mem_in=mem,
            mem_out=memory(controller),
            elapsed=wall,
            cpu_sum=cpu,
            info=info,
            **period,
        )
        if lift:
            assert len(controller.history) == k
            m.update(backend="Local", left=info["left"], width=info["width"])
        else:
            m.update(backend=info["backend"], exposures=[a for a, _ in path])
            assert not info["orbit_allowed"] and info["backend"] == "midpoint"
            # This policy offers one finite accepted endpoint. Do not silently skip substeps.
            assert digest(y) == previous == digest(path[0][1]) and path[0][0] == 0
            assert len(path) == (1 if z is None else 2)
            if z is not None:
                assert path[-1][0] == driver.exposure(p)[0]
        calls.append(m)
        if z is None or wall > LIMIT:
            m["stop"] = info.get("status") if z is None else "budget"
            break
        if not all(np.all(np.isfinite(q)) for q in z):
            m["stop"] = "nonfinite"
            break
        m["output"] = digest(z)
        submitted.append(z)
        y = z
    solve_rss = rss()
    check = perf_counter()
    assert digest(common) == before
    targets = [ref.root(a) for a in trajectory(key)]
    common_score = score(common, targets[0])
    converted = score(entered, targets[0])
    roundtrip = norm(matrix(common) - matrix(entered))
    assert roundtrip < 1.0e-10 and converted["upper"] < 0.01 and common_score["upper"] < 0.01
    first = None
    for m, z, target in zip(calls, submitted, targets[1:]):
        m["check"] = score(z, target)
        assert m["output"] == m["check"]["hash"]
        if first is None and m["check"]["upper"] >= 0.01:
            first = m["k"]
        m["diagnostic"] = first is not None and m["k"] > first
    observed = perf_counter() - check
    result = dict(
        **job,
        pid=os.getpid(),
        start_ns=init,
        end_ns=time.time_ns(),
        thread_env={s: os.environ[s] for s in THREADS},
        common=common_score,
        converted=converted,
        roundtrip=roundtrip,
        setup=setup,
        calls=calls,
        wall=wall,
        cpu=cpu,
        rss=solve_rss,
        worker_rss=rss(),
        common_load=loading,
        observer=observed,
        first_failure=first,
        completed=len(submitted),
        passed=len(submitted) == len(JS) and first is None and wall <= LIMIT and rss() < 2048,
    )
    if job["pair"] == 1:
        archive = out / "outputs"
        archive.mkdir(exist_ok=True, parents=True)
        for k, z in enumerate(submitted, 1):
            with (archive / f"{key}-{job['method']}-{k}.gz").open("xb") as f:
                f.write(encode(z))
    write(out / "logs" / (job["name"] + ".json"), result)
    print(
        job["name"],
        "s",
        round(wall, 4),
        "first failure",
        first,
        "errors %",
        *[round(m["check"]["raw"] * 100, 6) for m in calls if "check" in m],
        flush=True,
    )


def main():
    assert __debug__ and all(os.environ[s] == "1" for s in THREADS)
    args = sys.argv[1:]
    if args and args[0] == "worker":
        initialize()
        measure(list(schedule())[int(args[1])], Path(args[2]))
        return
    out = Path(args[0]).resolve() if args else HERE
    config = manifest()
    write(out / "manifest.json", config)
    for i, job in enumerate(schedule()):
        subprocess.run(
            [sys.executable, "-Bu", "-m", __spec__.name, "worker", str(i), str(out)], check=True
        )


if __name__ == "__main__":
    main()
