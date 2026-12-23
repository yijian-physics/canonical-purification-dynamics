"""Second freeze. Correct the full predicted marginal drift on an overlap."""

import numpy as np
from .solver import Context, old, adj, norm, embed, matrices, paired, rows, compact, joint


class Revised(Context):
    gain = 1.6
    current = 1.0
    memory = 1.0

    def correct(self, l, w, g, x, z, meta, target, log):
        """Carry a signed density innovation through the next overlapping map.

        The sole stored tensor is a small error matrix. At a moving boundary
        only its partial trace on the overlap survives. A crossing or a gap
        in the stream cannot silently be treated as the identity.
        """
        a, b, gap, step, age, lo, hi = self.mem[-1]
        i = max(l, a)
        h = min(a + b, l + w) - i
        if h < 1 or step != len(self.history) or age >= self.depth:
            log.update(
                reason="disjoint"
                if h < 1
                else ("intervening gate" if step != len(self.history) else "age")
            )
            return g, z, target
        self.clock["feedback_attempts"] += 1
        log.update(age=age + 1, overlap=h, lo=min(lo, log["lo"]), hi=max(hi, log["hi"]))
        delta = old.sub(gap, b, i - a, h)
        rho = old.marginal(x, w)

        def linear(H, r):
            s, u = np.linalg.eigh((r + adj(r)) * 0.5)
            return u @ ((adj(u) @ H @ u) / (np.maximum(s[:, None] + s[None, :], 0) + 1e-7)) @ adj(u)

        # Lift the overlapping physical discrepancy to W and evolve it by
        # the entire channel, even when it straddles the old boundary.
        H = embed(linear(delta, old.sub(rho, w, i - l, h)), i - l, w)
        innovation = self._map(H @ rho + rho @ H, l)
        b = old.marginal(z, w)
        # Previous transported innovation plus the new fitting error.
        innovation = self.memory * innovation
        H = linear(innovation + self.current * (target - b), b)
        z0 = matrices(z, w)
        # A symmetric infinitesimal filter tangent at the *signed* amplitude.
        shift = paired(0.5 * (H @ z0 + z0 @ H), z, w)
        change = shift * min(self.gain, 0.002 / (norm(shift) + 1e-20))
        log.update(raw=norm(shift), request=norm(change), innovation=norm(innovation))
        if norm(change) < 1e-9:
            log.update(reason="tiny")
            return g, z, target + innovation
        extra = compact(rows(z, 0, w), rows(z + change, 0, w))
        defect = old.defect(extra)
        zz = extra.act(z)
        log.update(
            change=norm(z - zz),
            residual=norm(zz - z - change),
            rank=len(extra.rotation),
            defect=defect,
        )
        self.clock["fits"] += 1
        self.clock["max_unitary_defect"] = max(self.clock["max_unitary_defect"], defect)
        if log["residual"] >= log["request"] or log["change"] > 0.00201:
            log.update(reason="rollback")
            return g, z, target + innovation
        # One effective unitary, one cut. No ungraded intermediate physical step.
        base = joint(g, extra)
        check = old.defect(base)
        assert norm(base.act(x) - zz) < 1e-9
        self.clock["feedback_accept"] += 1
        self.clock["max_rank"] = max(self.clock["max_rank"], len(base.rotation))
        meta.update(defect=max(meta["defect"], check), gate_rank=len(base.rotation))
        log.update(accepted=True, reason="accepted", effective_defect=check)
        return base, zz, target + innovation
