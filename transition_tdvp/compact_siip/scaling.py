"""Budgeted spatial S-II-P. All path choices use tensor data or measured residuals."""

from dataclasses import dataclass
import resource
import sys
from time import perf_counter
import numpy as np
from factor_tdvp.tangent_solver import tn
from ..general_offcritical.solver import solve
from ..unified_siip.solver import SolverConfig
from ..pump_scaling.kernels import _pauli, round_tangent, _round_pauli
from . import adaptive as old, defect, site, stream, tiles
from .adaptive import tt
from .real_action import RealAction
from .subspace import commuting, CommutingAction, Selected


@dataclass(frozen=True)
class Policy(old.Policy):
    stream: bool = True
    incremental: bool = True
    cache: bool = True
    algebra: bool = True
    select: float = 0.0
    inexact: float = 5.0e-7
    transport: bool = False
    workspace: int = 6_000_000
    rss_mib: int = 2048


class Tiled(tiles.Tiled):
    """Cache three fixed pivot slices. Form the fourth only by adjunction."""

    def __init__(self, z, x, cache=True):
        super().__init__(z, x)
        self.cache = cache
        if cache:
            self.blocks = [tiles.Tiled.fixed(self, p) for p in (0, 1, 3)]
            self.rt = self.R.conj().T
            self.lt = self.L.conj().T

    def fixed(self, p):
        if not self.cache:
            return super().fixed(p)
        if p == 2:
            return self.blocks[1].conj().T
        return self.blocks[p if p < 2 else 2]

    def __call__(self, v):
        if not self.cache:
            return super().__call__(v)
        a, b = self.arms(v)
        u, w = np.empty_like(a), np.empty_like(b)
        for j in range(2):
            x = self.tile(a[:, j] @ self.R + self.L @ b[:, j])
            y = self.tile(a[:, 2 + j] @ self.R + self.L @ b[:, 2 + j])
            for i in range(2):
                c = self.pair(self.fixed(2 * i) @ x + self.fixed(2 * i + 1) @ y)
                u[:, 2 * i + j] = c @ self.rt
                w[:, 2 * i + j] = self.lt @ c
        return 2 * self.read(u, w)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def storage(x):
    return sum(a.nbytes for a in x.tensors)


def grow(s, key, value):
    s[key] = max(s.get(key, 0), value)


class Runner(old.Runner):
    def __init__(self, p, seconds):
        super().__init__(p, seconds)
        if p.shift:
            raise ValueError("unshifted system required")
        self.prior = None
        self.info.update(
            matvecs=0,
            action_s=0.0,
            active_dim=0,
            select_s=0.0,
            fallbacks=0,
            inexact_steps=0,
            transport_s=0.0,
            warm=0,
            restarts=0,
            scratch_bytes=0,
            history_bytes=0,
            adaptive_misses=0,
            details=[],
            incremental_cut=0.0,
        )

    def check(self):
        super().check()
        if rss() > self.p.rss_mib:
            raise ArithmeticError("RSS limit")

    def accept(self, t, y):
        super().accept(t, y)
        s = self.info
        s["history_bytes"] += sum(a.nbytes for a in y)
        if s["steps_log"]:
            s["steps_log"][-1].update(
                {
                    k: s[k]
                    for k in (
                        "active_dim",
                        "matvecs",
                        "scratch_bytes",
                        "fallbacks",
                        "history_bytes",
                    )
                }
            )
            if s["details"]:
                d = s["details"][-1]
                s["steps_log"][-1].update(active=d["active"], full=d["full"], method=d["method"])

    def mix(self, x, *terms):
        s = self.info
        tick = perf_counter()
        grow(s, "sum_bytes", storage(x) + sum(storage(f) for _, f in terms))
        grow(
            s,
            "potential_rank",
            max(
                sum(f.tensors[j].shape[-1] for _, f in terms) + a.shape[-1]
                for j, a in enumerate(x.tensors)
            ),
        )
        if self.p.incremental and len(terms) > 1:
            # Round only the increments. Reject a lossy staged reduction.
            c, y = terms[0]
            kept = 0.0
            for d, f in terms[1:]:
                u = tn.add(y, f, beta=d / c)
                grow(s, "work_rank", u.bond_dimension())
                grow(s, "sum_alloc", storage(u))
                z, _ = _pauli(u)
                y, _, info = _round_pauli(z, 3 * self.p.cap, False, self.p.tol * 0.001)
                kept += abs(c) * info["force_cut_norm"]
                del u, z
            grow(s, "attempt_cut", kept)
            if kept <= self.p.tol * 0.05:
                terms = ((c, y),)
                grow(s, "incremental_cut", kept)
            else:
                s["fallbacks"] += 1
        s["retract_s"] += perf_counter() - tick
        return super().mix(x, *terms)

    def force(self, x, target=None):
        self.check()
        s, p = self.info, self.p
        t = perf_counter()
        z = old.make_space(x)
        f = z.frame
        cap = 16 * p.workspace
        compact = False
        if (
            not self.tiles
            and not p.stream
            and x.bond_dimension() ** 3 * 16 * self.width > p.workspace
        ):
            raise ArithmeticError("source workspace limit")
        pick = perf_counter()
        if not self.tiles and target is None and p.algebra:
            data = commuting(x, self.source)
            if data:
                try:
                    a = CommutingAction(z, data, cap)
                    compact = True
                except ValueError:
                    s["fallbacks"] += 1
        s["select_s"] += perf_counter() - pick
        if compact:
            method = "local"
            grow(s, "local_cache", max(a.source_cache, a.action_cache))
            grow(s, "local_live_bound", a.source_cache + 5 * a.scratch)
            s["closed_calls"] = s.get("closed_calls", 0) + int(a.closed)
            grow(s, "scratch_bytes", a.scratch)
        elif self.tiles:
            method = "tile"
            a = Tiled(z, x, p.cache)
            # Fixed tensors and temporary blocks in the four-site contraction.
            block = 16 * (a.d * a.e) ** 2
            grow(s, "tile_bytes", block)
            grow(s, "tile_cache", 3 * block if p.cache else 0)
            grow(
                s,
                "scratch_bytes",
                max(block, 16 * max(a.d**2 * 4 * len(a.R), a.L.shape[1] * 4 * a.e**2)),
            )
        else:
            method = "sweep"
            r = f.ranks
            widths = [h[-1].stop for h in f._cuts]
            cache = sum(8 * 4 * r[j + 1] * 2 * len(x.tensors[j]) * widths[j] for j in range(1, f.n))
            peak = max(
                8 * 4 * max(r[j : j + 2]) * 2 * max(x.tensors[j].shape) * max(widths[j : j + 2])
                for j in range(f.n)
            )
            grow(s, "real_cache", cache)
            grow(s, "scratch_bytes", peak)
            if peak > cap or (cache + 4 * peak + rss() * 2**20) > p.rss_mib * 2**20:
                raise ArithmeticError("action workspace limit")
            a = RealAction(z, x)
            grow(s, "train_bytes", storage(a.train))
        s["setup_s"] += perf_counter() - t
        t = perf_counter()

        def source(rails, y):
            if self.tiles:
                return a.source(rails, None if y is x else y)
            if p.stream:
                b = stream.project(y, z, rails, s, p.workspace, self.check)
                grow(s, "scratch_bytes", 16 * s["stream_peak"])
                return b
            return rails(y, z)

        b = a.source() if compact else source(self.source, x)
        if target is not None:
            b = source(self.goal, target) - b
        s["source_s"] += perf_counter() - t
        count = s["matvecs"]
        scale = float(np.linalg.norm(b))
        tol = p.rtol
        if p.inexact and target is not None:
            tol = max(tol, min(0.002, p.inexact / max(scale, 1.0e-15)))
            s["inexact_steps"] += int(tol > p.rtol)

        def op(v):
            self.check()
            start = perf_counter()
            out = a(v)
            s["action_s"] += perf_counter() - start
            s["matvecs"] += 1
            return out

        tick = perf_counter()
        sel = None
        if not compact and p.select and s["forces"] % 8 != 0:
            probe = Selected(f, b, p.select)
            if probe.dimension < 0.90 * z.dimension:
                sel = probe
        s["select_s"] += perf_counter() - tick
        tick = perf_counter()
        initial = None
        if p.transport and target is None and self.prior is not None and not compact and not sel:
            # Filter *through* the current operator, eliminating null components.
            w = z.encode(self.prior)
            u = op(w)
            if np.linalg.norm(u) > 0.001 * np.linalg.norm(w):
                ku = op(u)
                guess = float(b @ ku) / max(float(ku @ ku), 1.0e-30)
                if np.linalg.norm(b - guess * ku) < 0.55 * scale and np.linalg.norm(
                    guess * u
                ) < 2 * np.linalg.norm(w):
                    initial = guess * u
                    s["warm"] += 1
            if initial is None:
                s["restarts"] += 1
        s["transport_s"] += perf_counter() - tick
        start = perf_counter()
        cfg = SolverConfig(iterations=p.iterations, rtol=tol)
        it = 0
        omitted = 0.0
        active = len(b)
        if sel:
            active = sel.dimension
            u, log = solve(lambda h: sel.read(op(sel.lift(h))), sel.read(b), config=cfg)
            v = sel.lift(u)
            it = log["iterations"]
            rel = float(np.linalg.norm(op(v) - b) / max(scale, 1.0e-16))
            omitted = rel
            if rel > tol:
                sel = None
                s["fallbacks"] += 1
        if not sel:
            v, log = solve(op, b, initial=initial, config=cfg)
            it += log["iterations"]
            rel = log["relative_residual"]
            if initial is not None and rel > tol:
                s["restarts"] += 1
                v, log = solve(op, b, config=cfg)
                it += log["iterations"]
                rel = log["relative_residual"]
            active = len(b)
        s["solve_s"] += perf_counter() - start
        grow(s, "krylov_bytes", 16 * 8 * active)
        grow(s, "active_dim", active)
        start = perf_counter()
        if compact:
            v = a.lift(v)
        if target is None:
            radial = z.encode(x)
            v -= radial * (v @ radial)
        if self.tiles or compact:
            vel, cut = round_tangent(z, v, 2 * p.cap, return_info=True)
        else:
            vel, cut = a.finish(v, 2 * p.cap)
        if p.transport and target is None:
            self.prior = vel
        s["retract_s"] += perf_counter() - start
        if target is None and s["forces"] % 24 == 0:
            start = perf_counter()
            post = z.encode(vel)
            if compact:
                # Independently check *all* omitted legs in the full frame.
                rhs = source(self.source, x)
            else:
                rhs = b
            proj = (a if self.tiles else RealAction(z, x))(post) - rhs
            kept, new, _ = defect.split(f, proj)
            norm = max(scale, 1.0e-12)
            for k, d in dict(
                post_res=np.linalg.norm(proj) / norm,
                post_abs=np.linalg.norm(proj),
                missing=new / norm,
                retained=kept / norm,
            ).items():
                grow(s, k, d)
            s["probe_s"] += perf_counter() - start
            s["probes"] += 1
        grow(s, "force_cut", cut["force_cut_relative"])
        grow(s, "work_rank", vel.bond_dimension())
        grow(s, "max_dim", z.dimension)
        grow(s, "max_res", rel)
        s["misses"] += int(rel > p.rtol)
        s["adaptive_misses"] += int(rel > tol)
        for k in ("forces", "solves", "corrected"):
            s[k] += 1
        s["iterations"] += it
        s["details"].append(
            dict(
                method=method,
                active=active,
                full=z.dimension,
                iterations=it,
                matvecs=s["matvecs"] - count,
                rel=rel,
                source_norm=scale,
                rtol=tol,
                mismatch=omitted,
                negative=log["negative_curvature"],
                velocity=cut["force_input_norm"],
                work=vel.bond_dimension(),
                ranks=list(f.ranks),
            )
        )
        return vel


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


def expose(y, op, end, *, policy=Policy(), seconds=None):
    r = Runner(policy, seconds)
    r.accept(0.0, y)
    try:
        result = old.orbit(y, op, end, policy.join)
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
            old.implicit(r, y, op, end)
        else:
            r.coupled([end], list(old.jump_cores(len(y), op)))
    except TimeoutError:
        r.info["status"] = "budget"
    except (np.linalg.LinAlgError, ArithmeticError) as e:
        r.info["status"] = str(e)
    return r.finish()
