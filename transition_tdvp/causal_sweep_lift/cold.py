"""Context choice from mass defect and the estimated size of polar proposals."""

from ..predictor_drift_lift.solver import Lift as Previous, workspace


class Context(Previous):
    tolerance = 0.01

    def more(self, q):
        if self.geometry:
            return None
        w, r = q["w"], q["r"]
        more = super().more(q)
        if w == 6 and r == 6 and self.n > 7:
            # A root-mass error is quadratic in a transverse amplitude.
            # Use its square root as a second, independent halo indicator.
            q["mass_risk"] = (2 * q["deficit"]) ** 0.5
            if q["mass_risk"] > 0.3 * self.tolerance:
                more = (6, 8)
        if more == (4, 6) and self.n >= 7:
            # A polar with many exterior columns can be more expensive than
            # a direct larger-support proposal. Check its storage before use.
            l = q["left"]
            cols = self.y.tensors[l].shape[0] * self.y.tensors[l + 3].shape[-1]
            if cols >= 128:
                # Every centered six-site candidate is one of these neighbors.
                starts = range(max(0, l - 2), min(l, self.n - 6) + 1)
                mem = max(workspace(self.y, i, 6, i, 6)[0] for i in starts)
                q["direct_bytes"] = mem
                if mem <= self.workspace_bytes:
                    return (6, 6)
        if more == (6, 8) and w == 6 and r == 6:
            l = q["left"]
            cols = self.y.tensors[l].shape[0] * self.y.tensors[l + 5].shape[-1]
            if cols > 64:
                # Large blocks use the previous transport already. Do not
                # repeat the expensive polar for a small-context refinement.
                q["halo_cost_limit"] = True
                return None
        return more
