"""Use the archived midpoint implementation. Vary only numerical work parameters."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from ..accumulation_control import siip


def make(opts):
    cls = siip.Controller if (opts["scale"], opts["iterations"]) == (1.0, 17) else Grid
    a = cls(25, stopping="legacy", budget="legacy")
    a.settings = opts
    return a


class Grid(siip.Controller):
    """Legacy stopping path of Controller.expose with two extra Policy parameters."""

    def expose(self, y, op, end, *, seconds=None):
        if end == 0:
            return super().expose(y, op, end, seconds=seconds)
        assert end > 0 and self.stopping == self.budget == "legacy"
        start = perf_counter()
        q = -0.5 * np.expm1(-2 * end)
        weak = q < 0.04
        if weak:
            seed, meta = siip.prediction(y, op, q, self.predictor)
            base = self.policy(seed)
        else:
            base = siip.solver.Policy(orbit=False)
            meta = {}
        p = replace(base, scale=self.settings["scale"], iterations=self.settings["iterations"])
        left = None if seconds is None else max(0.0, seconds - (perf_counter() - start))
        path, s = siip.solver.expose(y, op, end, policy=p, seconds=left)
        if s["status"] == "complete":
            e = self.indicators(s, y, path[-1][1], q)
            s["indicators"] = e
            s["soft_warning"] = bool(
                e["local"] > p.local
                or e["predicted_remaining"] > self.allowance
                or e["predicted_solve"] > 0.5 * self.allowance
                or e["pre_shift"] > 1.5 * p.incoming
                or e["retrace"] > 1.5 * p.cut
                or e["update_trim"] > 0.5 * p.cut
            )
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
