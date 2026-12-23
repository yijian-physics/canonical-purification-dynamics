"""Observers run after a gate. No score or exact state is returned to the lift."""

import numpy as np
from ..cmi_loss_lift.s120 import reduced, entropy, unfold


def positive(r):
    vals, vecs = np.linalg.eigh((r + r.conj().T) / 2)
    if min(vals) < -1.0e-11 or abs(vals.sum() - 1) > 1.0e-10:
        raise ArithmeticError("split reference lost positivity or normalization")
    p = vals[vals > 0]
    return (vecs * np.sqrt(vals.clip(min=0))) @ vecs.conj().T, -p @ np.log(p)


def exact_op(r, op):
    """Independent split propagation on physical density or coherent root."""
    n = len(r).bit_length() - 1
    ii = np.arange(len(r))
    i, j = n - 1 - op.j, n - op.j - op.width
    if op.kind in ("z", "zz"):
        bit = (ii >> i) & 1
        if i != j:
            bit = bit ^ ((ii >> j) & 1)
        z = np.exp(-1j * op.arg * (1 - 2 * bit))
        return (z[:, None] * r) * z.conj()[None, :]
    order = ii ^ (1 << i) ^ (1 << j)
    f = r[order][:, order]
    if op.kind == "mix":
        return (1 - op.arg) * r + op.arg * f
    if op.kind == "w":
        return f
    u = np.cos(op.arg)
    v = np.sin(op.arg)
    return u**2 * r + v**2 * f + 1j * u * v * (r[:, order] - r[order])


class Prefix:
    def __init__(self, r):
        self.r = r
        self.y, self.s = positive(r)
        self.n = len(r).bit_length() - 1

    def advance(self, op, left, width, gate):
        post = exact_op(self.r, op)
        detail = {}
        if op.kind == "mix":
            new, s = positive(post)
            window = range(left, left + width)
            # BE and B are unchanged, hence these two entropy increments
            # give I_in(S:E|B) - I_out(S:E|B) on the entire physical input.
            gain = entropy(reduced(post, self.n, window)) - entropy(reduced(self.r, self.n, window))
            fit = gate.act(unfold(self.y, self.n, left, width)[None])[0]
            detail = dict(
                loss=s - self.s - gain,
                local=np.linalg.norm(fit - unfold(new, self.n, left, width)),
                fit_residual=gate.residual,
            )
            self.y, self.s = new, s
        else:
            self.y = exact_op(self.y, op)
        self.r = post
        return detail


def quality(y, target):
    herm = (y + y.conj().T) / 2
    return dict(
        error=np.linalg.norm(y - target),
        norm_drift=abs(np.linalg.norm(y) - 1),
        hermiticity=np.linalg.norm(y - y.conj().T),
        negative=np.linalg.norm(np.linalg.eigvalsh(herm).clip(max=0)),
    )
