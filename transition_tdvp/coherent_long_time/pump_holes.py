"""Positive small-hole MPO for the late-time open-chain pump."""

import hashlib
import numpy as np
from factor_tdvp.tangent_solver import tn


def core_digest(state):
    digest = hashlib.sha256()
    for core in state.tensors:
        a = np.asarray(core, dtype="<f8", order="C")
        digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _annihilation(mode):
    """Jordan–Wigner sum of annihilation operators in physical site order."""
    n = len(mode)
    I, Z = np.eye(2), np.diag([1.0, -1.0])
    c = np.array([[0.0, 1.0], [0.0, 0.0]])
    for i, u in enumerate(mode):
        w = np.zeros((2, 2, 2, 2))
        w[0, :, :, 0] = Z
        w[0, :, :, 1] = u * c
        w[1, :, :, 1] = I
        yield w[0 : 1 if i == 0 else 2, :, :, 1 if i == n - 1 else 0 :]


def _mode_vector(n, k):
    sites = np.arange(n)
    u = np.cos((sites + 0.5) * (np.pi * k / n))
    return (
        np.where(sites % 2 == 0, 1.0, -1.0) * u * np.sqrt((1.0 if k == 0 else 2.0) / n)
    )


def _sum_hole_map(root, mode, a, b):
    """Apply b*X + a*d X d† as a positive superoperator of bond at most five."""
    n = root.n
    out = tn.MPS(n)
    for i, (core, d) in enumerate(zip(root.tensors, _annihilation(mode))):
        dl, _, dr = core.shape
        # Fused MPO bra and ket paths for the hole operator.
        z = np.einsum(
            "auib,lijr,cvjd->lacuvrbd", d, core.reshape(dl, 2, 2, dr), d, optimize=True
        )
        z = z.reshape(dl * d.shape[0] ** 2, 4, dr * d.shape[-1] ** 2)
        if i == 0:
            z *= a
        if b > 0 and n == 1:
            z += b * core
        elif b > 0 and i == 0:
            z = np.concatenate((b * core, z), axis=2)
        elif b > 0 and i == n - 1:
            z = np.concatenate((core, z), axis=0)
        elif b > 0:
            full = np.zeros((dl + z.shape[0], 4, dr + z.shape[-1]))
            full[:dl, :, :dr] = core
            full[dl:, :, dr:] = z
            z = full
        out.tensors[i] = z
    out.max_bond = out.bond_dimension()
    out.center = n - 1
    return out


def hole_plan(root, target):
    """Replace the fastest almost-filled modes by |1><1| until the error limit."""
    if not np.isfinite(target) or not 0 <= target < np.sqrt(2.0):
        raise ValueError("target must lie in [0,sqrt(2))")
    a, b = root.pairs()
    # The actual pair input, including a dark-mode switch, sets the order.
    order = np.argsort(a, kind="stable")
    chord = 0.5 * (a * a + (b - 1.0) ** 2)
    with np.errstate(divide="ignore"):
        loss = -np.log1p(-np.minimum(1.0, chord[order]))
    budget = -np.log1p(-0.5 * target**2)
    cumulative = np.cumsum(loss)
    dropped = int(np.searchsorted(cumulative, budget, side="right"))
    keep = sorted((int(k) for k in order[dropped:]), key=lambda k: (b[k] != 0, k))
    weight = cumulative[dropped - 1] if dropped else 0.0
    return keep, float(np.sqrt(-2 * np.expm1(-weight)))


def hole_mpo(root, target=1e-4, max_bond=128, max_bytes=128_000_000):
    """Export a positive physical-site MPO without tensor truncation.

    Returns (None, audit) when the exact construction exceeds the resource cap.
    Bounds include the modal approximation and exclude floating-point roundoff.
    """
    keep, error = hole_plan(root, target)
    n = len(root.empty)
    a, b = root.pairs()
    bond = 1
    for k in keep:
        bond *= 4 if b[k] == 0 else 5
        if n > 1 and (bond > max_bond or 32 * n * bond * bond > max_bytes):
            return None, dict(
                status="resource_limit",
                active_modes=len(keep),
                required_bond_at_least=bond,
                mask_error=error,
            )
    out = tn.MPS(n)
    full = np.array([0.0, 0.0, 0.0, 1.0]).reshape(1, 4, 1)
    out.tensors = [full.copy() for _ in range(n)]
    for k in keep:
        out = _sum_hole_map(out, _mode_vector(n, k), a[k], b[k])
    return out, dict(
        status="completed",
        active_modes=len(keep),
        mask_error=error,
        stored_bond=out.bond_dimension(),
        bytes=sum(t.nbytes for t in out.tensors),
        kept=[int(k) for k in keep],
        core_sha256=core_digest(out),
    )
