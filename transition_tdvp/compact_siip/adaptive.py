"""Spatial Galerkin root evolution on a physical MPO."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import tn

from ..general_offcritical.solver import solve
from ..pump_scaling.kernels import _pauli, make_space, round_root
from ..unified_siip.solver import SolverConfig
from . import defect as audit
from . import site
from .orbit import orbit
from .real_action import RealAction
from .source import FactorizedSource
from .tensor import distance
from .tiles import Rails, Tiled, fits


@dataclass(frozen=True)
class Policy:
    cap: int = 80
    opening: float = 0.001
    join: float = 0.001
    tol: float = 2.5e-5
    iterations: int = 48
    rtol: float = 2e-5
    motion: float = 0.20
    curvature: float = 0.001
    local: bool = True
    shift: float = 0.0
    optimized: bool = True
    implicit: bool = True
    newton: int = 6
    seed: float = 0.65


def tt(y):
    a = tn.MPS(len(y), max_bond=max(b.shape[-1] for b in y))
    a.tensors = list(y)
    a.center = len(y) - 1
    return a


def ledger():
    return dict(
        backend="spatial",
        status="complete",
        seconds=0.0,
        forces=0,
        solves=0,
        steps=0,
        retries=0,
        max_rank=0,
        work_rank=0,
        max_dim=0,
        max_res=0.0,
        compression=0.0,
        setup_s=0.0,
        solve_s=0.0,
        source_s=0.0,
        retract_s=0.0,
        opening_s=0.0,
        steps_log=[],
        misses=0,
        iterations=0,
        corrected=0,
        leak=0.0,
        predict_s=0.0,
        rank_retries=0,
        probe_s=0.0,
        probes=0,
        rank_growth=0,
        force_cut=0.0,
        post_res=0.0,
        post_abs=0.0,
        missing=0.0,
        retained=0.0,
    )


class Runner:
    def __init__(self, p, seconds):
        self.p = p
        self.start = perf_counter()
        self.budget = seconds
        self.info = ledger()
        self.states = []
        self.trial = np.inf
        self.engine = "input"

    def check(self):
        if self.budget is not None and perf_counter() - self.start > self.budget:
            raise TimeoutError

    def accept(self, t, y):
        i = self.info
        if not np.isfinite(sum(float(np.linalg.norm(a)) for a in y)):
            raise ArithmeticError("nonfinite")
        rank = max(a.shape[-1] for a in y)
        i["max_rank"] = max(i["max_rank"], rank)
        i["work_rank"] = max(i["work_rank"], rank)
        if self.states:
            old = self.states[-1][1]
            i["rank_growth"] += sum(a.shape[-1] > b.shape[-1] for a, b in zip(y, old))
            i["steps"] += 1
            i["steps_log"].append(
                dict(
                    elapsed_s=perf_counter() - self.start,
                    backend=self.engine,
                    max_rank=rank,
                    max_res=i["max_res"],
                    post_res=i["post_res"],
                    missing=i["missing"],
                    rank_growth=i["rank_growth"],
                    forces=i["forces"],
                    solves=i["solves"],
                    compression=i["compression"],
                    iterations=i["iterations"],
                    retries=i["retries"],
                )
            )
        self.states.append((float(t), list(y)))

    def finish(self):
        i = self.info
        i["seconds"] = perf_counter() - self.start
        i["backend"] = "+".join(dict.fromkeys(s["backend"] for s in i["steps_log"])) or "input"
        return self.states, i

    def force(self, x, target=None):
        self.check()
        s = self.info
        p = self.p
        t = perf_counter()
        # Guard the factorized tile workspace before a high-rank long-chain solve.
        if not self.tiles and x.bond_dimension() ** 3 * 16 * self.width > 6_000_000:
            raise ArithmeticError("source workspace limit")
        z = make_space(x)
        a = Tiled(z, x) if self.tiles else RealAction(z, x)
        s["setup_s"] += perf_counter() - t
        t = perf_counter()
        b = a.source(self.source) if self.tiles else self.source(x, z)
        if target is not None:
            b = (a.source(self.goal, target) if self.tiles else self.goal(target, z)) - b
        s["source_s"] += perf_counter() - t
        t = perf_counter()

        def op(v):
            self.check()
            return a(v) if not p.shift else a(v) + p.shift * v

        v, log = solve(op, b, config=SolverConfig(iterations=p.iterations, rtol=p.rtol))
        rel = log["relative_residual"]
        if p.shift:
            rel = np.linalg.norm(a(v) - b) / max(np.linalg.norm(b), 1.0e-16)
        s["solve_s"] += perf_counter() - t
        t = perf_counter()
        radial = z.encode(x)
        if target is None:
            v -= radial * (v @ radial)
        if self.tiles:
            from ..pump_scaling.kernels import round_tangent

            f, cut = round_tangent(z, v, 2 * p.cap, return_info=True)
        else:
            f, cut = a.finish(v, 2 * p.cap)
        s["retract_s"] += perf_counter() - t
        s["force_cut"] = max(s["force_cut"], cut["force_cut_relative"])
        # Inspect the retracted velocity in the actual two-site frame.
        if target is None and s["forces"] % 24 == 0:
            tick = perf_counter()
            post = z.encode(f)
            proj = (Tiled(z, x) if self.tiles else RealAction(z, x))(post) - b
            kept, new, _ = audit.split(z.frame, proj)
            denom = max(np.linalg.norm(b), 1.0e-12)
            s["post_res"] = max(s["post_res"], np.linalg.norm(proj) / denom)
            s["post_abs"] = max(s["post_abs"], np.linalg.norm(proj))
            s["missing"] = max(s["missing"], new / denom)
            s["retained"] = max(s["retained"], kept / denom)
            s["probe_s"] += perf_counter() - tick
            s["probes"] += 1
        s["forces"] += 1
        s["solves"] += 1
        s["corrected"] += 1
        s["max_dim"] = max(s["max_dim"], len(v))
        s["max_res"] = max(s["max_res"], rel)
        s["misses"] += int(rel > p.rtol)
        s["iterations"] += log["iterations"]
        s["work_rank"] = max(s["work_rank"], f.bond_dimension())
        return f

    def mix(self, x, *terms):
        t = perf_counter()
        for c, f in terms:
            x = tn.add(x, f, beta=c)
        self.info["work_rank"] = max(self.info["work_rank"], x.bond_dimension())
        # Independent per-cut tail selection with a soft ceiling. Retry only the
        # retraction when a larger spatial basis is needed.
        current = self.info["max_rank"]
        limit = min(self.p.cap, max(8, 2 * current))
        y, cut = round_root(x, limit, relative_tol=self.p.tol)
        if cut > self.p.tol * 1.01 and limit < self.p.cap:
            self.info["rank_retries"] += 1
            y, cut = round_root(x, self.p.cap, relative_tol=self.p.tol)
        self.info["retract_s"] += perf_counter() - t
        self.info["compression"] = max(self.info["compression"], cut)
        return y

    def coupled(self, times, gen):
        self.engine = "coupled"
        tick = perf_counter()
        self.tiles = fits(len(self.states[-1][1])) and self.p.optimized
        self.width = max(a.shape[-1] for a in gen)
        self.source = Rails(list(gen)) if self.tiles else FactorizedSource(gen)
        x = tt(self.states[-1][1])
        x, cut = round_root(x, self.p.cap, relative_tol=self.p.tol * 0.05)
        self.info["initial_cut"] = cut
        self.info["compression"] = max(self.info["compression"], cut)
        if len(self.states) == 1:
            self.states[0] = (self.states[0][0], list(x.tensors))
        t = self.states[-1][0]
        self.info["setup_s"] += perf_counter() - tick
        for end in times:
            while t < end - 1.0e-14:
                k1 = self.force(x)
                target = min(self.trial, self.p.motion / max(tn.norm(k1), 1e-20))
                h = (end - t) / max(1, int(np.ceil((end - t) / target - 1e-10)))
                while True:
                    if h < 1.0e-12:
                        raise ArithmeticError("step underflow")
                    k2 = self.force(self.mix(x, (h / 2, k1)))
                    k3 = self.force(self.mix(x, (h / 2, k2)))
                    defect = h * distance(k2, k3) / 6
                    ratio = (self.p.curvature / max(defect, 1e-30)) ** (1 / 3)
                    self.trial = h * min(2.0, max(0.2, 0.90 * ratio))
                    if defect <= self.p.curvature:
                        break
                    h = self.trial
                    self.info["retries"] += 1
                k4 = self.force(self.mix(x, (h, k3)))
                x = self.mix(x, (h / 6, k1), (h / 3, k2), (h / 3, k3), (h / 6, k4))
                t = end if t + h >= end - 1.0e-14 else t + h
                self.accept(t, x.tensors)

    def predict(self, y, H, L):
        tick = perf_counter()
        if not self.p.local or max(a.shape[-1] for a in y) > 4:
            return False
        q, _, _ = site.canonical(y)
        r, _, _ = site.canonical(site.flip(y))
        _, loss = site.assign(q, r, H, L)
        self.info["leak"] = max(self.info["leak"], loss)
        self.info["predict_s"] += perf_counter() - tick
        return loss < 1.0e-6

    def init(self, times, strings, gen):
        H, L = strings
        n = len(gen)
        init = [np.array([1.0, 0.0, 0.0, 0.0]).reshape(1, 4, 1)] * n
        self.accept(0.0, init)
        t = min(self.p.opening, times[1])
        start = perf_counter()
        y = site.opening([[1.0, 0.0]] * n, H, L, t, cap=min(12, self.p.cap))
        self.info["opening_s"] = perf_counter() - start
        self.engine = "open"
        self.accept(t, site.physical(y))
        eligible = self.predict(y, H, L)
        if max(a.shape[-1] for a in y) <= 4:
            start = perf_counter()
            logs = []
            v = site.field(y, H, L, logs)
            u = audit.insertions(y, v)
            state = site.physical(y)
            vel = site.physical(u)
            test = audit.local(state, vel, gen)
            s = self.info
            s.update(
                predicted=test["local"],
                pred_abs=test["local_abs"],
                pred_kept=test["retained"],
                pred_missing=test["missing"],
                pred_site=logs[0][1],
                pred_solves=logs[0][2],
            )
            eligible = eligible and test["local"] < 1.0e-5
            s["predict_s"] += perf_counter() - start
        if not eligible:
            return
        self.engine = "site"
        for end in times[1:]:
            while t < end - 1e-14:
                self.check()
                h = min(0.4 * t, 0.055, end - t)
                tick = perf_counter()
                logs = []
                trial = site.step(y, h, H, L, logs)
                s = self.info
                s["solve_s"] += perf_counter() - tick
                s["solves"] += sum(m for _, _, m in logs)
                s["forces"] += len(logs)
                s["max_res"] = max(s["max_res"], max(r for _, r, _ in logs))
                s["max_dim"] = max(s["max_dim"], max(a.size for a in y))
                if max(m[0] for m in logs) > 1e-6 or s["max_res"] > 1.0e-5:
                    s["retries"] += 1
                    return
                t = end if t + h >= end - 1.0e-14 else t + h
                y = trial
                self.accept(t, site.physical(y))


def evolve(y, times, generator, *, policy=Policy(), strings=None, seconds=None):
    runner = Runner(policy, seconds)
    try:
        generator = list(generator)
        if y is None:
            runner.init(times, strings, generator)
        else:
            runner.accept(times[0], y)
        if runner.states[-1][0] < times[-1]:
            runner.coupled(times, generator)
    except TimeoutError:
        runner.info["status"] = "budget"
    except (np.linalg.LinAlgError, ArithmeticError) as e:
        runner.info["status"] = str(e)
    return runner.finish()


def jump_cores(n, op):
    idle = np.eye(4)
    for i in range(n):
        u = op.get(i, np.eye(2))
        w = np.zeros((2, 4, 4, 2), complex)
        w[0, :, :, 0] = np.kron(u, u.conj())
        w[1, :, :, 1] = idle
        if i == 0:
            w = w[:1] - w[1:]
        if i == n - 1:
            w = w.sum(axis=-1, keepdims=True)
        yield w


def expose(y, op, end, *, policy=Policy(), seconds=None):
    r = Runner(policy, seconds)
    r.accept(0.0, y)
    try:
        result = orbit(y, op, end, policy.join)
        if result is not None:
            result[1]["seconds"] = perf_counter() - r.start
            return result
        if policy.local and max(a.shape[-1] for a in y) <= 4:
            pauli, real = _pauli(tt(y))
            if real and r.predict(pauli.tensors, [], [(1.0, op)]):
                r.engine = "site"
                s = r.info
                tick = perf_counter()
                i, hist, loss, res = site.channel(pauli.tensors, op, end)
                s["max_dim"] = pauli.tensors[i].size
                s["solve_s"] = perf_counter() - tick
                s["max_res"] = res
                for t, core in hist:
                    s["solves"] += 4
                    s["forces"] += 4
                    a = list(y)
                    a[i] = site.physical([core])[0]
                    r.accept(t, a)
                return r.finish()
        if policy.implicit and all(
            np.linalg.norm(np.kron(a, a.conj()) @ np.kron(a, a.conj()) - np.eye(4)) < 1.0e-12
            for a in op.values()
        ):
            implicit(r, y, op, end)
        else:
            r.coupled([end], list(jump_cores(len(y), op)))
    except TimeoutError:
        r.info["status"] = "budget"
    except (np.linalg.LinAlgError, ArithmeticError) as e:
        r.info["status"] = str(e)
    return r.finish()


def implicit(r, y, op, end):
    """Finite channel in the endpoint midpoint rule. Newton corrections are
    projected at each current trial. No diagonalization or channel output oracle."""
    start = perf_counter()
    r.engine = "midpoint"
    r.tiles = fits(len(y)) and r.p.optimized
    probability = -0.5 * np.expm1(-2 * end)
    g = list(jump_cores(len(y), op))
    g[0][0, :, :, 0] *= probability
    g[0][0, :, :, 1] *= -(1.0 - probability)
    identity = [np.eye(4).reshape(1, 4, 4, 1)] * len(y)
    cls = Rails if r.tiles else FactorizedSource
    r.width = 2
    r.goal = cls(g)
    r.source = cls(identity)
    image = y.copy()
    for i, u in op.items():
        image[i] = np.kron(u, u.conj()) @ image[i]
    x = tt(y)
    ratio = r.p.seed * np.sqrt(probability)
    r.info["setup_s"] += perf_counter() - start
    z = r.mix(x, (ratio, tt(image)))
    for k in range(r.p.newton):
        v = r.force(z, x)
        mag = tn.norm(v)
        z = r.mix(z, (1.0, v))
        if mag < 8.0e-5:
            break
    r.info["newton_update"] = mag
    r.accept(end, z.tensors)
