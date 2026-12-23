"""CMI on the original physical density. No bath step is subdivided here."""

import numpy as np

from ...adaptive_local_lift.solver import start
from .core import basis, compact


def marginal(a, l, w):
    h = l + w // 2
    head = tail = np.ones((1, 1))
    for j in range(h):
        c = a[j]
        if j < l:
            c = c[:, [0, 3], :].sum(1, keepdims=True)
        head = (head @ c.reshape(len(c), -1)).reshape(-1, c.shape[-1])
    for j in reversed(range(h, len(a))):
        c = a[j]
        if j >= l + w:
            c = c[:, [0, 3], :].sum(1, keepdims=True)
        tail = (c.reshape(-1, c.shape[-1]) @ tail).reshape(len(c), -1)
    perm = [*range(0, 2 * w, 2), *range(1, 2 * w, 2)]
    return (head @ tail).reshape((2,) * (2 * w)).transpose(perm).reshape(2**w, -1)


def change(distance, w):
    a = min(max(distance, 1.0e-15), 1 - 2.0 ** (-w))
    return float(a * np.log(2**w - 1) - a * np.log(a) - (1 - a) * np.log1p(-a))


def entropy(x, trace_error):
    eigen = np.linalg.eigvalsh((x + x.T.conj()) / 2)
    p = eigen[eigen > 0]
    correction = -eigen[eigen < 0].sum() + abs(p.sum() - 1)
    p = p / p.sum()
    return -float(p @ np.log(p)), change((trace_error + correction) / 2, len(x).bit_length() - 1)


def local_gain(x, pos, d, p, err):
    a = np.arange(len(x)) ^ (
        (1 << (x.shape[0].bit_length() - 2 - pos)) | (1 << (x.shape[0].bit_length() - 1 - pos - d))
    )
    y = (1 - p) * x + p * x[np.ix_(a, a)]
    s1, r1 = entropy(x, err)
    s2, r2 = entropy(y, err)
    return s2 - s1, r1 + r2


def gains(y, err, k, p, full_gain):
    n = 2 * y.ndim + 1
    j = 2 * k
    cores, cut = compact(y, 1e-12)
    a = basis.embed(cores)
    e = (err + cut) * 2**y.ndim + 2.0e-10
    # Global entropy clipped eigenvalues on the same reachable support.
    # Include a numerical allowance for clipping, finite arithmetic and trace drift.
    whole = 2 * change(err * 2**y.ndim + 4.0e-10, n)
    fields = dict(j=j, gain=full_gain, cut=cut, trace=e)
    for w in [4, 6, 8]:
        if w >= n:
            continue
        l = start(n, j, 3, w)
        gain, unc = local_gain(marginal(a, l, w), j - l, 3, p, e)
        val = full_gain - gain
        fields.update({f"left{w}": l, f"L{w}": val, f"e{w}": whole + unc})
        assert val >= -whole - unc
    return fields
