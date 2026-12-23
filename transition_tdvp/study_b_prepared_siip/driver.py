"""One process, one immutable input, one trajectory. All observer work outside expose."""

from pathlib import Path
import gzip, sys, json, hashlib, os
from time import perf_counter as now, process_time as cpu
import numpy as np
from ..interacting_scaling.probes.observe import initialize, rss, digest, ref
from ..adaptive_spatial_siip.crossing_reference import matrix
from ..compact_siip import ranked
from ..interacting_scaling.probes import trial
from ..interacting_scaling.ranked import tune
from .bank.build import OUT, INDEX, channel

HERE = Path(__file__).resolve().parent
GUARD = 2.0e-6
X = np.array([[0.0, 1.0], [1.0, 0.0]])
norm = np.linalg.norm


def exposure(p):
    if not 0 < p < 1:
        raise ValueError(p)
    return (20.0 if p == 0.5 else -0.5 * np.log(abs(1.0 - 2 * p))), bool(p > 0.5)


def probability(u):
    return -0.5 * np.expm1(-2 * u)


def flip(y, ops):
    z = list(y)
    for j, o in ops.items():
        z[j] = np.kron(o, o.conj()) @ z[j]
    return z


def expose(y, op, u, arm, seconds, opts):
    if arm == "trial":
        return trial.expose(y, op, u, seconds)
    if arm == "tuned":
        return tune.expose(y, op, u, policy=tune.policy(), seconds=seconds)
    if arm in ("stock", "relaxed"):
        p = ranked.Policy(
            **(
                dict(newton=4, rtol=0.00025, tol=0.0003, newton_tol=0.0003, inexact=0.000005)
                if arm == "relaxed"
                else {}
            )
        )
        return ranked.expose(y, op, u, policy=p, seconds=seconds)
    if arm in ("proto", "two"):
        from importlib import import_module

        fn = import_module("." + arm, __package__)
        return fn.expose(y, op, u, policy=fn.Policy(**opts), seconds=seconds)
    if arm == "pilot":
        from . import pilot

        return pilot.expose(y, op, u, policy=pilot.Policy(**opts), seconds=seconds)
    if arm != "projected":
        raise ValueError(arm)
    from .solver import expose as solve, Policy

    return solve(y, op, u, policy=Policy(**opts), seconds=seconds)


def profile(y):
    return [a.shape[-1] for a in y[:-1]]


class Small:
    def __init__(self, key):
        row = self.row = json.loads(INDEX.read_text())[key]
        self.n = row["n"]
        with np.load(OUT / (key + ".npz")) as g:
            self.initial = [g[f"y{j}"] for j in range(self.n)]
            self.rho = g["rho"]
        if digest(self.initial) != row["hash"]:
            from .bank.build import checked

            row["hash"] = checked(key, row)
        assert digest(self.initial) == row["hash"]
        self.d = row["d"]
        self.theta = row.get("theta", 0.0)
        self.phase = np.exp(
            1j * self.theta * np.array([bin(i).count("1") for i in range(len(self.rho))])
        )

    def target(self, j, p):
        if p == 0:
            return self.rho
        if not self.theta:
            return channel(self.rho, self.n, j, self.d, p)
        r = (self.phase.conj()[:, None] * self.rho) * self.phase[None, :]
        a = channel(r, self.n, j, self.d, p)
        return (self.phase[:, None] * a) * self.phase.conj()[None, :]

    def measure(self, y, j, p):
        a = self.target(j, p)
        z = matrix(y)
        r = ref.root(a)
        # Compare against the intended density after the map. Input conversion
        # contributes directly to the observed distance.
        return dict(
            raw=norm(z - r), radius=0.0, herm=norm(z - z.conj().T), defect=norm(z @ z - a) / norm(a)
        )

    def advance(self, j, p):
        self.rho = self.target(j, p)


def record(q, y, j, u, p, role):
    r = q.measure(y, j, p)
    return dict(
        **r,
        upper=r["raw"] + r["radius"] + GUARD,
        digest=digest(y),
        role=role,
        j=j,
        u=u,
        p=p,
        bonds=profile(y),
        storage=sum(a.nbytes for a in y),
    )


def run(key, arm, opts=None, limit=None):
    opts = opts or {}
    if arm == "projected":
        from . import solver
    start = now()
    if key.startswith("big"):
        from .long import Large

        q = Large(key)
    else:
        q = Small(key)
    row = q.row
    y = [a.copy() for a in q.initial]
    primary = y
    load = now() - start
    t0 = now()
    layer = row["kind"] == "layer"
    n = q.n
    if limit is None:
        limit = 360 if layer else 180
    assert limit <= (360 if layer else 180)
    js = list(range(0, n - 2, 2)) if layer else [row["j"]]
    records = [record(q, y, js[0], 0.0, 0.0, "input")]
    wall = proc = 0.0
    status = "complete"
    calls = []
    rss0 = rss()
    peak_memory = rss0
    for j in js:
        if records[-1]["upper"] >= 0.01:
            status = "grade"
            break
        before = digest(y)
        t = now()
        c = cpu()
        p = row["p"]
        u, det = exposure(p)
        o = X if not q.theta else X * np.exp(1j * q.theta * np.array([[0, -1], [1, 0]]))
        op = {j: o, j + q.d - 1: o}
        z = None
        try:
            path, info = expose(y, op, u, arm, limit - wall - (now() - t), opts)
            if info["status"] == "complete" and path[-1][0] == u:
                z = flip(path[-1][1], op) if det else path[-1][1]
        except (
            ArithmeticError,
            ValueError,
            MemoryError,
            TimeoutError,
            np.linalg.LinAlgError,
            RuntimeError,
        ) as err:
            path = [(0.0, y)]
            info = dict(status="exception", error=repr(err))
        seconds = now() - t
        cost = cpu() - c
        mem = rss()
        peak_memory = max(mem, peak_memory)
        wall += seconds
        proc += cost
        assert digest(y) == before and digest(q.initial) == row["hash"]
        start_idx = len(records)
        assert path[0][0] == 0 and digest(path[0][1]) == before
        for h, a in path[1:]:
            records.append(record(q, a, j, h, probability(h), "mix"))
        if det and z is not None:
            records.append(record(q, z, j, u, p, "flip"))
        calls.append(
            dict(
                j=j,
                u=u,
                det=det,
                input=before,
                seconds=seconds,
                cpu=cost,
                rss=mem,
                start=start_idx,
                end=len(records),
                info=info,
            )
        )
        if wall > limit:
            status = "budget"
        elif z is None:
            status = info["status"] if info["status"] != "complete" else "partial"
        elif any(a["upper"] >= 0.01 for a in records[start_idx:]):
            status = "grade"
        elif now() - t0 - wall > 600:
            status = "observer"
        if status != "complete":
            break
        q.advance(j, p)
        y = z
    assert digest(primary) == row["hash"]
    obs = now() - t0 - wall
    if getattr(q, "estimated", False) and status in ("complete", "grade"):
        status = "unverified"
    if obs > 600:
        status = "observer"
    return dict(
        key=key,
        arm=arm,
        opts=opts,
        policy_hash=hashlib.sha256(
            (HERE / ((arm if arm in ("pilot", "proto", "two") else "solver") + ".py")).read_bytes()
        ).hexdigest()
        if arm in ("projected", "pilot", "proto", "two")
        else None,
        limit=limit,
        status=status,
        wall=wall,
        cpu=proc,
        rss=peak_memory,
        rss0=rss0,
        worker_rss=rss(),
        load=load,
        observer=obs,
        input=row["hash"],
        peak=max(a["upper"] for a in records),
        calls=calls,
        records=records,
    )


def scalar(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def save(path, r):
    data = json.dumps(r, allow_nan=False, default=scalar, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    initialize()
    name, key, arm = sys.argv[1:4]
    path = HERE / "runs" / (name + ".json.gz")
    if not path.exists():
        r = run(key, arm, **(json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}))
        save(path, r)
        print(
            name,
            key,
            arm,
            r["status"],
            len(r["calls"]),
            round(r["peak"], 7),
            round(r["wall"], 4),
            round(r["rss"], 2),
            flush=True,
        )
