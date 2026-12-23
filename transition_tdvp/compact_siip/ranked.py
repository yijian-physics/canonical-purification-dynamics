"""Rank-controlled physical S-II-P. All branches use input tensors and solver costs."""

from . import rank_tail, rank_retry
from factor_tdvp.tangent_solver import tn
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from ..pump_scaling.kernels import _pauli, round_tangent
from ..unified_siip.solver import SolverConfig
from . import adaptive as old, scaling, stream, sweep_tiles, defect, site
from .scaling import grow, tt
from .sweep_action import SweepAction
from .sweep_tol import newton_rtol
from .sweep_path import PathPolicy, evolve as _path


@dataclass(frozen=True)
class Policy(scaling.Policy):
    cache_mib: int = 640
    use_tiles: bool = True
    rank_aware: bool = True
    sweep: bool = True
    rank_control: bool = True
    loose: float = 0.00035
    local_tol: float = 0.00013
    newton_tol: float = 0.00011
    fixed_track: bool = True
    floor: int = 8
    retry: bool = True


class Runner(scaling.Runner):
    def short_path(self, y, times, g):
        """Propose a single-site step only for broad, costly incoming frames.
        Reject fast motion and excessive tail loss before committing any output."""
        p, s = self.p, self.info
        dims = [a.shape[-1] for a in y[:-1]]
        if (
            not p.fixed_track
            or not p.rank_control
            or old.fits(len(y))
            or not dims
            or max(dims) > p.cap
            or sum(r * r for r in dims) < 16**2 * len(dims)
        ):
            return False
        remaining = None if self.budget is None else self.budget - (perf_counter() - self.start)
        cfg = PathPolicy(
            max_step=0.5,
            iterations=min(21, p.iterations),
            workspace=p.workspace,
            rss_mib=p.rss_mib,
            cache_mib=p.cache_mib,
            streamed=p.sweep,
        )
        path, stat = _path(y, times, g, cfg, remaining)
        for key in ("setup_s", "source_s", "solve_s", "retract_s", "action_s"):
            s[key] += stat[key]
        s["matvecs"] += stat["action_calls"]
        grow(s, "work_rank", stat["work_rank"])
        grow(s, "compression", max(stat["cuts"], default=0.0))
        s["initial_cut"] = stat["initial_cut"]
        s["short_s"] = stat["seconds"]
        for f in stat["forces"]:
            for key in ("solves", "forces", "corrected"):
                s[key] += 1
            s["iterations"] += f["iterations"]
            s["misses"] += int(not f["converged"])
            grow(s, "max_res", f["relative_residual"])
            grow(s, "max_dim", f["dim"])
            grow(s, "scratch_bytes", max(f["source_peak"], f["scratch_bytes"]))
            grow(s, "real_cache", f["cache_bytes"])
            s["details"].append(dict(method="one", active=f["dim"], full=f["dim"], **f))
        if stat["status"] != "budget" and (
            stat["status"] != "complete" or s["compression"] > 0.004
        ):
            s["fallbacks"] += 1
            s["retries"] += 1
            return False
        self.engine = "one"
        self.accept(*path[0])
        for (t, z), (elapsed, forces, calls) in zip(path[1:], stat["checkpoints"]):
            self.accept(t, z)
            s["steps_log"][-1].update(
                elapsed_s=elapsed,
                forces=forces,
                solves=forces,
                matvecs=calls,
                iterations=sum(f["iterations"] for f in stat["forces"][:forces]),
            )
        s["status"] = stat["status"]
        return True

    def mix(self, x, *terms):
        if not self.p.rank_control or self.tiles:
            return super().mix(x, *terms)
        start = perf_counter()
        s = self.info
        p = self.p
        goal = (
            p.newton_tol
            if self.engine == "midpoint"
            else (
                p.local_tol if s["details"] and s["details"][-1]["method"] == "local" else p.loose
            )
        )
        if len(terms) > 1:
            c, y = terms[0]
            kept = 0.0
            for d, f in terms[1:]:
                u = tn.add(y, f, beta=d / c)
                grow(s, "work_rank", u.bond_dimension())
                z, _ = _pauli(u)
                y, _, info = scaling._round_pauli(z, 3 * p.cap, False, p.tol * 0.001)
                kept += abs(c) * info["force_cut_norm"]
            grow(s, "attempt_cut", kept)
            if kept <= p.tol * 0.05:
                terms = ((c, y),)
                grow(s, "incremental_cut", kept)
            else:
                s["fallbacks"] += 1
        for c, f in terms:
            x = tn.add(x, f, beta=c)
        grow(s, "work_rank", x.bond_dimension())
        z, cut, tails, growth = rank_tail.compress(x, p.cap, goal, p.floor)
        if s["details"]:
            s["details"][-1].update(tail_max=max(tails), tail_distance=cut, expanded=growth)
        # One independent tighter retraction near the tail limit, per call.
        # The temporary comparison does not feed a physical observer back.
        if (
            cut > 0.8 * goal
            and s["details"]
            and "tail_check" not in s
            and x.bond_dimension() <= p.cap
        ):
            trial, _ = old.round_root(x, p.cap, p.tol)
            gap = old.distance(z, trial)
            s["tail_check"] = gap
            s["details"][-1]["trial_gap"] = gap
            if gap > 1.6 * goal:
                z = trial
                s["rank_retries"] += 1
        if cut > 1.5 * goal:
            s["rank_retries"] += 1
            precise, loss = old.round_root(x, p.cap, p.tol)
            if s["details"]:
                s["details"][-1]["trial_gap"] = old.distance(z, precise)
            z, cut = precise, loss
        grow(s, "compression", cut)
        s["retract_s"] += perf_counter() - start
        return z

    def force(self, x, target=None):
        self.check()
        t = perf_counter()
        p, s = self.p, self.info
        if p.transport or p.select or not p.stream:
            raise ValueError("use the original controller for ablation switches")
        # Keep validated low-dimensional contractions on a closed local algebra.
        if not self.tiles and target is None and p.algebra and scaling.commuting(x, self.source):
            s["select_s"] += perf_counter() - t
            return super().force(x, target)
        if not self.tiles and not p.sweep:
            return super().force(x, target)
        z = old.make_space(x)
        f = z.frame
        if self.tiles:
            a = scaling.Tiled(z, x, p.cache)
            grow(s, "tile_cache", int(p.cache) * 48 * (a.d * a.e) ** 2)

            grow(
                s,
                "scratch_bytes",
                16 * max((a.d * a.e) ** 2, a.d**2 * 4 * len(a.R), a.L.shape[1] * 4 * a.e**2),
            )

            def source(rails, root):
                return a.source(rails, None if root is x else root)
        elif p.sweep:
            a = SweepAction(z, x, p.workspace, p.cache_mib)
            grow(s, "real_cache", a.cache_bytes)
            grow(s, "scratch_bytes", a.scratch_bytes)

            def source(rails, root):
                val = stream.project(root, z, rails, s, p.workspace, self.check)
                grow(s, "scratch_bytes", 16 * s["stream_peak"])
                return val
        else:
            return super().force(x, target)
        s["setup_s"] += perf_counter() - t
        t = perf_counter()
        b = source(self.source, x)
        if target is not None:
            b = source(self.goal, target) - b
        scale = np.linalg.norm(b)
        s["source_s"] += perf_counter() - t
        tol = p.rtol
        if target is not None and p.inexact:
            tol = (
                newton_rtol(p, scale, f.ranks, target)
                if p.rank_aware
                else max(p.rtol, min(0.002, p.inexact / max(scale, 1.0e-15)))
            )
            s["inexact_steps"] += int(tol > p.rtol)

        cfg = SolverConfig(iterations=p.iterations, rtol=tol)
        t = perf_counter()

        def counted(fn, v):
            self.check()
            tick = perf_counter()
            val = fn(v)
            s["matvecs"] += 1
            s["action_s"] += perf_counter() - tick
            return val

        def checked(v):
            return counted(a, v)

        if p.use_tiles and sweep_tiles.fits(a):
            method = "pivot"
            v, log = sweep_tiles.solve(a, b, cfg, apply=checked, count=counted)
        else:
            method = "tile" if self.tiles else "sweep"
            v, log = scaling.solve(checked, b, config=cfg)
        self.check()
        rel = log["relative_residual"]
        s["solve_s"] += perf_counter() - t
        t = perf_counter()
        if target is None:
            radial = z.encode(x)
            v -= radial * (radial @ v)
        vel, cut = round_tangent(z, v, 2 * p.cap, return_info=True)
        s["retract_s"] += perf_counter() - t
        if target is None and s["forces"] % 24 == 0:
            t = perf_counter()
            diff = a(z.encode(vel)) - b
            kept, missing, _ = defect.split(f, diff)
            grow(s, "post_abs", np.linalg.norm(diff))
            for name, num in [
                ("retained", kept),
                ("missing", missing),
                ("post_res", np.linalg.norm(diff)),
            ]:
                grow(s, name, num / max(scale, 1.0e-12))
            s["probe_s"] += perf_counter() - t
            s["probes"] += 1
        grow(s, "force_cut", cut["force_cut_relative"])
        grow(s, "work_rank", vel.bond_dimension())
        grow(s, "max_dim", z.dimension)
        grow(s, "active_dim", z.dimension)
        grow(s, "max_res", rel)
        s["misses"] += int(rel > p.rtol)
        s["adaptive_misses"] += int(rel > tol)
        for k in ("forces", "solves", "corrected"):
            s[k] += 1
        s["iterations"] += log["iterations"]
        s["details"].append(
            dict(
                method=method,
                active=z.dimension,
                full=z.dimension,
                iterations=log["iterations"],
                matvecs=log["matvecs"],
                rel=rel,
                source_norm=scale,
                rtol=tol,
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
        if y is not None and runner.short_path(y, times, generator):
            runner.info["kernel_s"] = runner.info["action_s"]
            return runner.finish()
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
    runner.info["kernel_s"] = runner.info["action_s"]
    return runner.finish()


def expose(y, op, end, *, policy=Policy(), seconds=None):
    if policy.retry:
        return rank_retry.expose_once(_expose, y, op, end, policy=policy, seconds=seconds)
    return _expose(y, op, end, policy=policy, seconds=seconds)


def _expose(y, op, end, *, policy, seconds):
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
