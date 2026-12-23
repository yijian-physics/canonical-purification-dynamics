"""Adaptive Schmidt truncation for the published overlap-context lift.

Only the current operation selects the split budget. All window choices, local
fits, prediction settings and trial selection come from accumulation_control.
"""

from dataclasses import replace

import numpy as np
from ..accumulation_control import lift
from ..accumulation_control.worker import operation, channel
from ..interacting_scaling.regression.lift import P, _pauli, mpo, _COORDS
from ..interacting_scaling.policy import stable_svd
from ..noncommuting_drive.protocol import decode


def initial(y, eps):
    """Fuse rounding into canonical conversion before paying for inflated ranks."""
    state, _ = _pauli(mpo(y))
    transform = P.conj().T @ _COORDS.T
    assert np.max(abs(transform.imag)) < 1e-13
    state.tensors = [transform.real @ x for x in state.tensors]
    temporary_peak = state.bond_dimension()
    state.move_center(0)
    budget = eps**2 / (len(y) - 1)
    losses = []
    for j in range(len(y) - 1):
        x = state.tensors[j]
        u, s, v = stable_svd(x.reshape(4 * len(x), -1))
        k = max(1, int(np.count_nonzero(np.cumsum(s[::-1] ** 2) > budget)))
        losses.append(float(s[k:] @ s[k:]))
        state.tensors[j] = u[:, :k].reshape(len(x), 4, k).copy()
        b = state.tensors[j + 1]
        state.tensors[j + 1] = ((s[:k, None] * v[:k]) @ b.reshape(len(b), -1)).reshape(k, 4, -1)
    state.center = len(y) - 1
    length = float(np.linalg.norm(state.tensors[-1]))
    if not abs(length**2 + sum(losses) - 1) < 1e-8:
        raise ArithmeticError("Lift requires normalized input")
    state.tensors[-1] /= length
    state.move_center(0)
    return state, dict(
        eps=eps,
        tails=losses,
        temporary_peak=temporary_peak,
        displacement=float(np.hypot(np.sqrt(sum(losses)), 1 - length)),
    )


class Adaptive(lift.Lift):
    def step_map(self, e, kick):
        j = e["j"]
        coherent = e["op"] == "kick"
        tol = kick if coherent else self.bath
        self.p = replace(self.p, cut=tol)
        if coherent:
            *_, lost = self.coherent(j, 3, decode(e["U"]))
        else:
            assert e["op"] == "bath"
            *_, lost = self.channel(j, 3, channel(operation(j, "xx"), e["q"]))
        # Both inherited splitters select the shortest SVD prefix with
        # squared tail <= tol**2/(width-1), then normalize the final center.
        if not (0 <= lost <= tol**2 * (1 + 1e-10)):
            raise ArithmeticError("Truncation budget exceeded")
        meta = dict(self.history[-1], discard=lost, cut=tol, work=self.work)
        if e["event"] == 1:
            meta["conversion"] = self.conversion
        return self.y.tensors, meta, "coherent" if coherent else "channel"


def make(y, opts, M=25):
    """Match lift.make(y,M), replacing only the conversion sweep and bond policy."""
    n = len(y)
    eps = float(opts["bath"])
    if not (0 < eps < 1 and M >= 1 and n > 3):
        raise ValueError("Invalid lift parameters")
    a = Adaptive(n, small=4e-5, cut=eps, eps=3e-5, m=20, cap=4 ** (n // 2))
    a.a, a.conversion = initial(y, min(0.0025, eps))
    a.bath = eps
    a.balanced, a.grow, a.feedback = True, True, False
    a.messages = {}
    a.horizon = max(1, min(M, 2 * n))
    a.limit = max(5e-6, min(4e-5, 0.0008 / M))
    return a
