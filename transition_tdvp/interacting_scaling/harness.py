"""Fresh starts. The solver only sees one gate or channel at a time."""

import gzip, sys, json, hashlib, threading, time, copy
from pathlib import Path
import numpy as np
from ..causal_sweep_lift import make_lift
from ..causal_sweep_lift.mesh import m, act, sha
from ..dynamical_markov.model import TIMES as CLOCKS
from ..adaptive_local_lift import large
from .physical import direct
from .physical.measure import root
from .operators import physical
from time import perf_counter as now

HERE = Path(__file__).resolve().parent
GUARD = 2e-6
norm = np.linalg.norm


def source(obj):
    return sha(sys.modules[obj.__class__.__module__].__file__)


def make(n, arm, options):
    if arm in ("base", "quick"):
        lift = make_lift(n)
        if arm == "quick":
            lift.iterations = 3
            lift.steer = False
        return lift
    if arm == "pro":
        from .pilot import Local
    else:
        from .policy import Local

    return Local(n, **options)


def drive(ctl, op, theta=0):
    mix, ops = physical(op, theta)
    return (ctl.channel if mix else ctl.coherent)(op.j, op.width, ops)


def metrics(ctl, op, before):
    q = ctl.history[-1]
    l, w = q["left"], q["width"]
    sites = [(l, w)] + [(a["off"], a["r"]) for a in q.get("queries", [])]
    a = min(x[0] for x in sites)
    b = max(x[0] + x[1] for x in sites)
    reads = max(b, before + 1) - min(a, before)
    c = ctl.bill()
    mix = op.kind in ("mix", "xnoise", "znoise")
    state = ctl.a if hasattr(ctl, "a") else ctl.y
    return dict(
        j=op.j,
        d=op.width,
        op=op.kind,
        p=op.arg,
        left=l,
        width=w,
        query=b - a,
        span=reads,
        cols=q.get("cols", 0),
        warm=q.get("sweep", False),
        moments=bool(q.get("moments")),
        cache=q.get("moment_bytes", 0),
        feedback=q.get("feedback", {}).get("accepted", False),
        cut=q["displacement"],
        defect=q["defect"],
        stored=q["rank"],
        work=c["work_bond"],
        depth=c["depth"],
        scratch=c.get("estimated_peak", 0),
        entries=sum(x.size for x in state.tensors),
        state_bytes=sum(x.nbytes for x in state.tensors),
        age=q.get("feedback", {}).get("age", 0),
        full=bool(q.get("full", False)),
        retained=q.get("retained", 0),
        omitted=q.get("omitted", 0.0),
        canonical=q.get("canon", 0.0),
        fit=q.get("fit", 0.0),
        split=q.get("split", 0.0),
        steps=q.get("steps", 0),
        response=q.get("response", ""),
        gate_rank=q.get("gate_rank", 0),
        movement=q.get("movement", 0),
        rejected=q.get("rejected", 0),
        mix=mix,
    )


class Dense:
    def __init__(self, n, v, theta, details):
        self.n, self.v, self.details = n, v, details
        self.r = self.x = self.rho = m.ref.rho(n, v, 0.0)
        self.phase = np.exp(1j * theta * np.array([bin(k).count("1") for k in range(2**n)]))
        self.theta = theta

    def branch(self):
        a = copy.copy(self)
        a.r = self.rho
        a.x = root(a.r)
        return a

    def step(self, ctl, op, row, g, h, finish, endspin, refresh, bath):
        r = direct.apply(self.r, op)
        z = root(r) if row["mix"] else direct.apply(self.x, op)
        live = m.matrix(ctl.y.tensors)
        if self.theta:
            live = (self.phase.conj()[:, None] * live) * self.phase[None, :]
        row["post"] = norm(live - z)
        if self.details or bath:
            if not self.theta:
                inc = act(self.x, self.n, row["left"], row["width"], g)
                row["one"] = norm(inc - z)
            if row["mix"]:
                l, w = row["left"], row["width"]
                if self.n - w <= 4:
                    row["best"] = m.optimum(
                        m.unfold(self.x, self.n, l, w), m.unfold(z, self.n, l, w)
                    )
        if not bath:
            if endspin:
                self.rho = direct.segment(self.rho, self.v, h)
            if refresh:
                self.rho = direct.apply(self.rho, op)
            if finish or endspin or refresh:
                y = root(self.rho)
                row.update(continuous=norm(live - y), splitting=norm(z - y))
        self.r, self.x = r, z


def run(
    n,
    v,
    arm="base",
    study="A",
    T=None,
    limit=180,
    h=0.025,
    theta=0.0,
    details=False,
    observe=True,
    continue_b=False,
    options=None,
    observer_limit=420,
):
    spec = locals().copy()
    screen = study == "screen"
    B = study == "B"
    if T is None:
        T = 1.2 if B else 2.0
    assert not screen or h == 0.025
    t0 = now()
    cpu = wall = 0.0
    seq = []
    start = now()
    cp = time.process_time()
    ctl = make(n, arm, options or {})
    clocks = [t for t in (CLOCKS if B else direct.TIMES) if t < T] + [T]
    mesh = list(direct.grid(clocks, h))
    first = direct.initialize(n, screen)
    if first:
        mesh.insert(0, (0.0, 0.0, False))
    wall += now() - start
    cpu += time.process_time() - cp
    obs = Dense(n, v, theta, details) if observe and n <= 9 else None
    big = large.Large(n, v) if observe and n > 9 and not screen and (v == 0 or v == 0.5) else None
    status = "complete"
    peak = 0.0
    failed = False
    done = 0.0
    why = None
    counter = 0
    resolved = True
    for t, dt, clock in mesh:
        for bath in [False, True] if B and clock else [False]:
            start = now()
            cp = time.process_time()
            live = ctl.duplicate() if bath else ctl
            ops = (
                m.lift.reconstruct(n, t)
                if bath
                else (first if not dt else direct.schedule(n, v, dt, screen))
            )
            wall += now() - start
            cpu += time.process_time() - cp
            ref = obs.branch() if bath and obs else obs
            if big:
                big.begin(t, dt, "B" if bath else "A")
            for i, op in enumerate(ops):
                refresh = op.kind in ("xnoise", "znoise")
                endspin = not bath and not refresh and i + 1 == len(ops) - (2 * n if screen else 0)
                last = i + 1 == len(ops)
                raw = live.a if hasattr(live, "a") else live.y
                before = raw.center
                k = min(6, n - 1)
                l = direct.start(n, op.j, op.width, k)
                cols = raw.tensors[l].shape[0] * raw.tensors[l + k - 1].shape[-1]
                start = now()
                cp = time.process_time()
                try:
                    left, w, g, loss = drive(live, op, theta)
                except (
                    MemoryError,
                    ArithmeticError,
                    np.linalg.LinAlgError,
                    RuntimeError,
                    ValueError,
                ) as e:
                    wall += now() - start
                    cpu += time.process_time() - cp
                    why = str(e)
                    status = "rejected"
                    break
                sec = now() - start
                wall += sec
                cpu += time.process_time() - cp
                row = metrics(live, op, before)
                if arm in ("base", "quick"):
                    row["cols"] = cols
                    row["full"] = bool(row["moments"] and cols * 4**k == 4**n)
                row.update(
                    t=t,
                    h=dt,
                    bath=bath,
                    clock=clock and last,
                    last=last,
                    i=i,
                    seconds=sec,
                    elapsed=wall,
                    radius=0.0,
                )
                if ref:
                    ref.step(live, op, row, g, dt, last, endspin, refresh, bath)
                elif big and (v == 0 or t <= 0.01):
                    phase = "B" if bath else "A"
                    x, r = big.gate(live.y, op, phase)
                    row.update(post=x, radius=r)
                    if last and not bath:
                        y, d, _ = big.end(live.y, t, phase)
                        row.update(continuous=y, delta=d)
                else:
                    resolved = False
                if "post" in row:
                    upper = max(
                        row["post"] + row["radius"], row.get("continuous", 0) + row.get("delta", 0)
                    )
                    lower = max(
                        row["post"] - row["radius"], row.get("continuous", 0) - row.get("delta", 0)
                    )
                    row["guard"] = upper + GUARD
                    peak = max(peak, row["guard"])
                    if row["guard"] >= 0.01:
                        failed = True
                        if not (bath and continue_b):
                            status = "miss" if lower + GUARD >= 0.01 else "bound"
                seq.append(row)
                if wall > limit:
                    status = "time"
                if now() - t0 - wall > observer_limit:
                    status = "observer"
                if m.rss() >= 1980:
                    status = "memory"
                if status != "complete":
                    break
            print(
                n,
                v,
                arm,
                study,
                t,
                bath,
                len(seq),
                round(wall, 3),
                round(peak, 7),
                status,
                why,
                flush=True,
            )
            if status != "complete":
                break
        if status != "complete":
            break
        done = t
    if status == "complete":
        if failed:
            status = "miss"
        elif not resolved:
            status = "unverified"
    return dict(
        spec=spec,
        status=status,
        why=why,
        solver=source(ctl),
        wall=wall,
        cpu=cpu,
        observer=now() - t0 - wall,
        peak=peak if peak else None,
        rss=m.rss(),
        done=done,
        seq=seq,
    )


def execute(name, spec):
    path = HERE / "lift" / (name + ".json.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    r = run(**spec)
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(
                    r, default=lambda x: x.item(), allow_nan=False, separators=(",", ":")
                ).encode(),
                mtime=0,
            )
        )


if __name__ == "__main__":
    threading.Thread(target=m.watchdog, daemon=True).start()
    execute(sys.argv[1], json.loads(sys.argv[2]))
