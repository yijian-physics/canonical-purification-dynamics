"""Physical and two-site defect measurements with arbitrary generator rails.

The inputs are physical root and velocity MPOs with row-major index pairs.
This observer can evaluate a compressed velocity outside the tangent.
"""

import numpy as np

from factor_tdvp.tangent_solver import tn

from ..pump_scaling.kernels import _encode_real, _pauli, make_space
from .real_action import RealAction
from .source import FactorizedSource


def _product(env, a, b):
    p, g, l, k = env.shape
    r = a.shape[2]
    h = b.shape[2]
    z = (env @ b.reshape(k, -1)).reshape(p, g, l, 2, 2, h)
    out = np.tensordot(z, a.reshape(l, 2, 2, r), axes=((2, 3), (0, 2)))
    return out.transpose(0, 4, 2, 1, 5, 3).reshape(p, 4, g, r, h)


def physical(y, v, generator, *, floor=1.0e-12, max_elements=4_000_000):
    """Untruncated shared QR of L(Y²), YV and VY with a storage guard.

    At each cut the three terms have a common orthonormal basis on the
    left. Right indices are still split into the original MPO rails.
    Early cuts with more columns than rows already have the minimal
    elementary row count, so the identity is a valid left isometry.
    """
    w = list(generator)
    if len(y) != len(v) or len(y) != len(w) or not y or floor <= 0:
        raise ValueError("mismatched trains or invalid floor")
    rho = left = right = np.ones((1, 1, 1, 1))
    peak = 0
    for k, (a, b, op) in enumerate(zip(y, v, w)):
        p = 4 * len(rho)
        d = a.shape[-1]
        e = b.shape[-1]
        width = max(op.shape[0], op.shape[-1])
        work = p * (width * d * d + 2 * d * e)
        peak = max(work, peak)
        if work > max_elements:
            raise MemoryError("diagnostic contraction budget")
        c = np.tensordot(_product(rho, a, a), op, axes=((1, 2), (2, 0)))
        c = c.transpose(0, 3, 4, 1, 2).reshape(p, op.shape[-1], d, d)
        f = _product(left, a, b).reshape(p, 1, d, e)
        h = _product(right, b, a).reshape(p, 1, e, d)
        if k == len(y) - 1:
            if c.shape[1:] != (1, 1, 1) or (d, e) != (1, 1):
                raise ValueError("expected open MPO boundaries")
            scale = np.linalg.norm(c)
            absolute = np.linalg.norm(c - f - h)
            return dict(
                rhs=float(scale),
                full_abs=float(absolute),
                full=float(absolute / max(scale, floor)),
                work_elements=peak,
            )
        if c.size + f.size + h.size >= p * p:
            rho, left, right = c, f, h
        else:
            cols = np.concatenate([x.reshape(p, -1) for x in (c, f, h)], axis=1)
            tri = np.linalg.qr(cols, mode="r")
            z = op.shape[-1] * d * d
            rho = tri[:, :z].reshape(-1, op.shape[-1], d, d)
            left = tri[:, z : z + d * e].reshape(-1, 1, d, e)
            right = tri[:, z + d * e :].reshape(-1, 1, e, d)


def split(frame, z):
    """Separate retained one-site motion and double-complement innovations.

    Earlier blocks have a left complement built into their coordinates.
    The unrestricted last block needs a separate left projection.
    """
    if frame.width != 2:
        raise ValueError("two-site frame required")
    innovations = []
    for j, (q, cols) in enumerate(frame.shapes):
        block = z[frame.offsets[j] : frame.offsets[j + 1]].reshape(q, cols)
        right = frame.right.tensors[j + 1].real.reshape(-1, cols)
        d = block - (block @ right.T) @ right
        if j == frame.n - 2:
            left = frame.left.tensors[j].real.reshape(q, -1)
            d = d - left @ (left.T @ d)
        innovations.append(float(np.linalg.norm(d)))
    total = np.linalg.norm(z)
    new = np.linalg.norm(innovations)
    retained = np.sqrt(max(0.0, total * total - new * new))
    return float(retained), float(new), innovations


def train(y):
    t = tn.MPS(len(y), max_bond=max(a.shape[-1] for a in y))
    t.tensors = list(y)
    t.center = len(y) - 1
    return t


def local(y, v, generator, *, floor=1.0e-12):
    """Exact two-site projection of the actual residual even after rounding."""
    x = train(y)
    frame = make_space(x)
    b = FactorizedSource(generator)(x, frame)
    pauli, _ = _pauli(train(v))
    az = 2 * _encode_real(frame.frame, RealAction(frame, x).ops, pauli)
    z = b - az
    retained, missing, bonds = split(frame.frame, z)
    scale = np.linalg.norm(b)
    return dict(
        projected_rhs=float(scale),
        local_abs=float(np.linalg.norm(z)),
        local=float(np.linalg.norm(z) / max(scale, floor)),
        retained=retained,
        missing=missing,
        strongest=int(np.argmax(bonds) + 1),
        strongest_norm=max(bonds),
        dimension=frame.dimension,
    )


def insertions(y, velocities):
    """Sum of one-core velocities, in the same physical basis as y."""
    out = []
    for i, a in enumerate(y):
        core = np.zeros((2 * len(a), 4, 2 * a.shape[-1]), dtype=np.result_type(a, complex))
        l = len(a)
        r = a.shape[-1]
        core[:l, :, :r] = a
        core[l:, :, r:] = a
        if i in velocities:
            core[:l, :, r:] = velocities[i]
        if i == 0:
            core = core[:1]
        if i == len(y) - 1:
            core = core[:, :, r:]
        out.append(core)
    return out
