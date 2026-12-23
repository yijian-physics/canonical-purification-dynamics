"""Transfer the frozen Local kernel to the existing physical channel interfaces."""

from time import perf_counter as tick, process_time
import json, gzip, threading, sys, os, subprocess
from dataclasses import asdict
import numpy as np
from ...context_corrected_lift.solver import kraus
from ...pump_scaling.kernels import _pauli
from ...projected import _COORDS
from ...adaptive_spatial_siip.transfer import mpo
from ...adaptive_local_lift.transfers import channels, observer
from ...local_lift_comparison import pump
from ...adaptive_local_lift.solver import start
from ..policy import Local
from ..pilot import P
from .replay import HERE, CASES, path, tr, legacy, watchdog, transfer, hashlib

SWAP = np.eye(4)[[0, 2, 1, 3]]


def convert(y, options):
    run = Local(len(y), **options)
    state, _ = _pauli(mpo(y))
    transform = P.conj().T @ _COORDS.T
    assert np.max(abs(transform.imag)) < 1.0e-13
    state.tensors = [transform.real @ a for a in state.tensors]
    state.move_center(0)
    state.move_center(len(y) - 1)
    state.move_center(0)
    run.a = state
    return run


def local_ops(term, n, width):
    if term.kind != "gain":
        return term.j, term.d, kraus(term.apply, term.j, term.d)
    # The exact marginal gain retains the Jordan-Wigner prefix inside the window.
    # Outside, the conjugating unitary drops out under the partial trace.
    l = start(n, term.j, term.d, width)
    left = term.j - l
    right = width - term.d - left
    u, v = pump.kraus(term.d, term.rate, term.h)
    I = np.eye(2**right)
    return (
        l,
        width,
        [
            np.kron(np.eye(2**left), np.kron(u, I)),
            np.kron(np.diag(pump.prefix_sign(left)), np.kron(v, I)),
        ],
    )


def dispatch(run, event):
    swaps, term = channels.route(run.n, event)
    for s in swaps:
        run.coherent(s, 2, SWAP)
    j, d, ops = local_ops(term, run.n, run.width)
    run.channel(j, d, ops)
    q = run.history[-1]
    for s in reversed(swaps):
        run.coherent(s, 2, SWAP)
    return dict(
        w=q["width"],
        left=q["left"],
        retained=q["retained"],
        full=q["full"],
        route_swaps=2 * len(swaps),
        displacement=q["displacement"],
        defect=q["defect"],
    )


def run(i):
    c = CASES[i]
    wall = tick()
    cpu = process_time()
    y, clocks, g, setup = tr.initial(c.family, c.prep)
    fingerprint = transfer.inputs(y, g)
    options = json.loads((HERE.parent / "policies.json").read_text())["new"]
    a = tick()
    solver = convert(y, options)
    stored = [(clocks[0], solver.y.tensors)]
    spent = tick() - a
    a = tick()
    prefix = observer.Prefix(c)
    obs = setup.pop("observer_s") + tick() - a
    rows = []
    for step, (u, t) in enumerate(zip(clocks, clocks[1:]), 1):
        a = tick()
        seq = channels.sequence(c, t - u)
        spent += tick() - a
        for k, event in enumerate(seq):
            if spent >= tr.budget(c):
                raise TimeoutError("solver budget")
            a = tick()
            with tr.candidate_only():
                meta = dispatch(solver, event)
            if k + 1 == len(seq):
                stored.append((t, solver.y.tensors))
            spent += tick() - a
            a = tick()
            prefix.advance(event)
            err, rad, _ = prefix.score(solver.y.tensors)
            rows.append(
                dict(
                    t=t,
                    step=step,
                    i=k,
                    j=event.j,
                    h=event.h,
                    bond=solver.a.bond_dimension(),
                    error=err,
                    radius=rad,
                    elapsed=spent,
                    **meta,
                )
            )
            obs += tick() - a
    a = tick()
    initial, *check = observer.check_clock(c, [(clocks[0], y), *stored])
    legacy.classify([initial, *check, *rows])
    assert abs(initial["error"] - check[0]["error"]) < 2e-7
    assert transfer.inputs(y, g) == fingerprint
    obs += tick() - a
    report = dict(
        wall=tick() - wall,
        cpu=process_time() - cpu,
        rss_total=tr.rss(),
        case=asdict(c),
        arm="local",
        id=i,
        policy=options,
        clocks=clocks,
        setup=setup,
        fingerprint=fingerprint,
        budget=tr.budget(c),
        seconds=spent,
        total=spent + sum(setup[k] for k in ["generator_s", "prepare_s", "conversion_s"]),
        observation=obs,
        bill=solver.bill(),
        status="complete",
        submitted=initial,
        check=check,
        prefix=rows,
        history=solver.history,
        sources={
            k: hashlib.sha256((HERE.parent / k).read_bytes()).hexdigest()
            for k in ["policy.py", "pilot.py", "policies.json"]
        },
    )
    payload = json.dumps(report, allow_nan=False, default=tr.encoding, separators=(",", ":"))
    with path(i, "local").open("xb") as f:
        f.write(gzip.compress(payload.encode(), mtime=0))
    print(i, spent, max(q["upper"] for q in check + rows), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert __debug__ and all(os.environ[k] == "1" for k in tr.THREADS)
        sys.addaudithook(tr.ban_archives)
        threading.Thread(target=watchdog, daemon=True).start()
        run(int(sys.argv[1]))
    else:
        (HERE / "logs").mkdir(exist_ok=True)
        for i in range(len(CASES)):
            if not path(i, "local").exists():
                subprocess.run([sys.executable, "-Bu", "-m", __spec__.name, str(i)], check=True)
