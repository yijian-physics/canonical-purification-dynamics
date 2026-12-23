"""Opt-in occupancy-aware predictors and diagnostics for projected S-II-P.

Only numerical state and the current operation enter this module. The actual
projected equation, rank control and endpoint map are evaluated by Study B.
"""

from dataclasses import replace
from time import perf_counter
import numpy as np
from ..study_b_prepared_siip import solver

tn = solver.tn
norm = np.linalg.norm


def prediction(y, op, q, choice):
    """Estimate occupied image weight before truncation, in physical coordinates."""
    image = list(y)
    for i, u in op.items():
        image[i] = np.kron(u, u.conj()) @ image[i]
    x, b = solver.old.tt(y), solver.old.tt(image)
    a = float(tn.overlap(x, b).real)
    c = max(0.0, min(a, 1.0)) * (1 - 2 * q)
    trial = 2 * q / (c + np.hypot(c, 2 * np.sqrt(q * (1 - q))))
    base = np.sqrt(q / (1 - q))
    beta = trial
    report = dict(overlap=a, beta_occupied=trial, beta_base=base)
    if choice == "legacy":
        beta = base
    elif choice == "projected":
        # Compress the response to one small local reduced density. Three
        # contractions give a quadratic polynomial for every proposed weight.
        l = min(op)
        w = max(op) - l + 1
        if w > 3:
            w = 1

        def reduced(z):
            z.move_center(0)
            z.move_center(z.n - 1)
            return solver.local_density(z.tensors, l, w)

        plus = reduced(tn.add(x, b))
        first, second = reduced(x), reduced(b)
        cross = plus - first - second
        target = (1 - q) * first + q * second

        def objective(u):
            return norm((first + u * cross + u * u * second) / (1 + 2 * a * u + u * u) - target)

        beta = min(
            [trial, base, base * 0.75, base * 0.5, base * 0.25, trial * 0.5, q], key=objective
        )
        report.update(projected=objective(beta), projected_base=objective(base))
    # Keep a relative Krylov solve from amplifying a machine-zero
    # source if an orthogonal opening made the predictor exact.
    if choice != "legacy" and abs(a) < 1.0e-10:
        beta *= 1.0 - 1.0e-5
    return beta / np.sqrt(q), dict(report, beta=beta)


class Controller:
    """Stateless per operation. The only persistent data are numerical settings."""

    def __init__(
        self,
        M,
        *,
        predictor="overlap",
        stopping="adaptive",
        budget="adaptive",
        horizon=1.0,
        accuracy=0.01,
    ):
        if (
            predictor not in {"overlap", "legacy", "projected"}
            or stopping not in {"adaptive", "two", "legacy"}
            or budget not in {"adaptive", "legacy", "trim", "cut", "solve"}
        ):
            raise ValueError("invalid projected policy")
        if M <= 0 or not np.isfinite(horizon) or horizon <= 0 or not 0 < accuracy < 1:
            raise ValueError("invalid map budget")
        self.predictor = predictor
        self.stopping = stopping
        self.budget = budget
        self.allowance = accuracy / max(1.0, M * horizon)
        self.accuracy = accuracy

    def rotated(self):
        """No numerical history is reused across operations."""

    def policy(self, seed):
        a = self.allowance
        mode = self.budget
        return solver.Policy(
            orbit=False,
            seed=seed,
            incoming=min(0.0019, a) if mode in {"adaptive", "trim"} else 0.0019,
            cut=min(0.0007, 0.4 * a) if mode in {"adaptive", "cut"} else 0.0007,
            rtol=min(0.005, 2.5 * a) if mode in {"adaptive", "solve"} else 0.005,
            local=min(0.0027, 0.24 * a) if self.stopping == "adaptive" else 0.0027,
            adaptive=self.stopping != "two",
        )

    @staticmethod
    def indicators(s, y, z, q):
        tail = s["details"][-1]
        correction = s["corrections"][-1]
        abs_res = tail["rel"] * tail["source_norm"]
        gap = max(np.sqrt(q), np.finfo(float).eps)
        return dict(
            predicted_remaining=correction**2 / (2 * gap),
            projected_defect=abs_res,
            predicted_solve=abs_res / (2 * gap),
            pre_shift=s["pre_cuts"][-1]["shift"],
            retrace=s["compression"],
            update_trim=tail.get("update_cut", 0.0),
            local=s["local_checks"][-1],
            branch_overlap=float(tn.overlap(solver.old.tt(y), solver.old.tt(z)).real),
        )

    def expose(self, y, op, end, *, seconds=None):
        start = perf_counter()
        if end == 0:
            return [(0.0, y)], dict(
                status="complete",
                backend="identity",
                orbit_allowed=False,
                seconds=perf_counter() - start,
            )
        if not np.isfinite(end) or end < 0 or not op:
            raise ValueError("invalid exposure")
        q = -0.5 * np.expm1(-2 * end)
        weak = q < 0.04
        if weak:
            seed, meta = prediction(y, op, q, self.predictor)
            p = self.policy(seed)
        else:
            # Keep the full finite-exposure seed and rank policy of Study B.
            p = solver.Policy(orbit=False, adaptive=self.stopping != "two")
            meta = {}

        def attempt(p):
            time_left = None if seconds is None else max(0.0, seconds - (perf_counter() - start))
            path, s = solver.expose(y, op, end, policy=p, seconds=time_left)
            if s["status"] == "complete":
                ind = self.indicators(s, y, path[-1][1], q)
                s["indicators"] = ind
                s["soft_warning"] = bool(
                    ind["local"] > p.local
                    or ind["predicted_remaining"] > self.allowance
                    or ind["predicted_solve"] > self.allowance * 0.5
                    or ind["pre_shift"] > 1.5 * p.incoming
                    or ind["retrace"] > 1.5 * p.cut
                    or ind["update_trim"] > 0.5 * p.cut
                )
            return path, s

        path, s = attempt(p)
        if (
            weak
            and self.stopping == "adaptive"
            and s["status"] == "complete"
            and s["soft_warning"]
            and (len(s["corrections"]) < 2 or s["corrections"][-1] > 0.02)
        ):
            # One bounded, fully charged restart from the same input.
            previous = s
            path, s = attempt(
                replace(
                    p,
                    adaptive=False,
                    tighten=False,
                    seed=(1 / np.sqrt(1 - q) if previous["corrections"][-1] > 0.02 else p.seed),
                    cap=p.cap,
                )
            )
            s["attempts"] = previous.pop("attempts") + [previous] + s["attempts"]
            s["pre_cuts"] = previous["pre_cuts"] + s["pre_cuts"]
        if s["status"] == "complete":
            e = s["indicators"]
            if (
                not np.isfinite(list(e.values())).all()
                or e["branch_overlap"] <= 0
                or (weak and s["corrections"][-1] > 0.05)
                or max(e["pre_shift"], e["retrace"], e["local"]) > self.accuracy
            ):
                s["status"] = "unsafe numerical endpoint"
        s.update(
            predictor=meta,
            allowance=self.allowance,
            small_exposure=bool(weak),
            seconds=perf_counter() - start,
        )
        if seconds is not None and s["seconds"] > seconds:
            s["status"] = "budget"
        if s["status"] != "complete":
            path = [(0.0, y)]
        return path, s
