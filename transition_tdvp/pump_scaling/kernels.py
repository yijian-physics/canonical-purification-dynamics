"""Equivalent pump kernels using the real Hermitian tensor gauge directly.

No covariance or density state is propagated here. The local Pauli coordinates
are real for the numerical roots produced by these roundings, avoiding an
unnecessary doubling of every auxiliary bond on the next frame construction.
"""

import numpy as np
from factor_tdvp.tangent_solver import tn
from galerkin_sylvester_tdvp.tangent_frame import TangentFrame
from ..projected import _COORDS, _transform


def _pauli(state):
    arrays = [np.einsum("ps,asb->apb", _COORDS.conj(), a) for a in state.tensors]
    local_real = all(
        np.linalg.norm(a.imag) <= 4e-15 * max(np.linalg.norm(a), 1e-300) for a in arrays
    )
    if local_real:
        cores = [a.real.copy() for a in arrays]
    else:
        # Real part of the full Pauli tensor, exactly as Hermitian rounding.
        cores = []
        for j, a in enumerate(arrays):
            u, v = a.real, a.imag
            if state.n == 1:
                z = u.copy()
            elif j == 0:
                z = np.concatenate((u, v), axis=2)
            elif j == state.n - 1:
                z = np.concatenate((u, -v), axis=0)
            else:
                z = np.concatenate(
                    (np.concatenate((u, v), axis=2), np.concatenate((-v, u), axis=2)),
                    axis=0,
                )
            cores.append(z)
    out = tn.MPS(state.n, max_bond=max(a.shape[-1] for a in cores))
    out.tensors, out.center = cores, state.n - 1
    return out, local_real


def _round(state, cap, normalize, relative_tol=0.0):
    """One orthogonal TT-SVD, retaining its exact discarded-mass accounting."""
    if cap < 1:
        raise ValueError("bond cap must be positive")
    y, _ = _pauli(state)
    return _round_pauli(y, cap, normalize, relative_tol)


def _round_pauli(y, cap, normalize, relative_tol=0.0):
    if not np.isfinite(relative_tol) or not 0 <= relative_tol < 1:
        raise ValueError("relative truncation tolerance must lie in [0,1)")
    y.move_center(0)
    original_norm = float(np.linalg.norm(y.tensors[0]))
    # TT-SVD discarded pieces are orthogonal. For a normalized root, reserve
    # the exact normalization correction: d^2/L^2 <= tol^2 - tol^4/4.
    fraction = relative_tol**2 * (1 - relative_tol**2 / 4 if normalize else 1)
    cut_budget = fraction * original_norm**2 / max(1, y.n - 1)
    discarded = 0.0
    for j in range(y.n - 1):
        a = y.tensors[j]
        core = a.reshape(4 * a.shape[0], a.shape[-1])
        try:
            u, s, vh = np.linalg.svd(core, full_matrices=False)
        except np.linalg.LinAlgError:
            if not np.isfinite(core).all():
                raise
            # QR iteration can resolve finite cores where divide-and-conquer fails.
            from scipy.linalg import svd

            u, s, vh = svd(core, full_matrices=False, lapack_driver="gesvd")
        if relative_tol:
            tails = np.r_[np.cumsum((s * s)[::-1])[::-1], 0.0]
            desired = max(1, int(np.flatnonzero(tails <= cut_budget)[0]))
        else:
            desired = max(1, int(np.count_nonzero(s > 1e-13 * s[0])))
        rank = min(cap, desired)
        discarded += float(np.sum(s[rank:] ** 2))
        y.tensors[j] = u[:, :rank].reshape(a.shape[0], 4, rank)
        y.tensors[j + 1] = np.tensordot(
            s[:rank, None] * vh[:rank], y.tensors[j + 1], axes=(1, 0)
        )
    kept = float(np.linalg.norm(y.tensors[-1]))
    if not np.isfinite(kept + discarded) or (normalize and kept == 0):
        raise ArithmeticError("nonfinite or zero Hermitian root")
    total = kept * kept + discarded
    ratio = discarded / total if total > 0 else 0.0
    distance = float(np.sqrt(2 * ratio / (1 + np.sqrt(max(0.0, 1 - ratio)))))
    if normalize:
        y.tensors[-1] /= kept
    y.max_bond, y.center = cap, y.n - 1
    y.tensors = [np.einsum("ps,apb->asb", _COORDS, a) for a in y.tensors]
    info = dict(
        force_cut_norm=float(np.sqrt(discarded)),
        force_cut_relative=float(np.sqrt(discarded) / original_norm)
        if original_norm
        else 0.0,
        force_input_norm=original_norm,
        force_kept_norm=kept,
        normalized_cut=distance,
    )
    return y, distance, info


def round_root(state, cap, relative_tol=0.0):
    """Normalize and Hermitian-round, plus distance from normalized input.

    The distance is exact up to floating arithmetic for a Hermitian input;
    arbitrary non-Hermitian inputs are outside the canonical-root contract.
    """
    return _round(state, cap, True, relative_tol)[:2]


def round_force(state, cap, relative_tol=0.0):
    """Hermitian-round without normalizing the physical force magnitude."""
    return _round(state, cap, False, relative_tol)[0]


def round_tangent(space, coordinates, cap, relative_tol=0.0, return_info=False):
    """Decode and compress in Pauli coordinates before returning physical cores.

    Avoids two opposite local basis transforms on the wide, uncompressed
    tangent MPO. The physical force and its truncation criterion are unchanged.
    """
    if cap < 1:
        raise ValueError("bond cap must be positive")
    y = space.frame.decode(space.lift(coordinates))
    y.tensors = [a.real for a in y.tensors]
    force, _, info = _round_pauli(y, cap, False, relative_tol)
    return (force, info) if return_info else force


class Space:
    """The same real two-site tangent space, avoiding a redundant gauge SVD."""

    def __init__(self, state):
        gauge, local_real = _pauli(state)
        if not local_real:
            # Generic complex gauges can double rank under realification.
            # The legacy real Hermitian sweep resolves the original root cap.
            gauge, _ = _pauli(round_force(state, state.bond_dimension()))
        self.frame = TangentFrame(gauge, "two")
        self.dimension = self.frame.dimension
        self.support = "none"

    def lift(self, v):
        value = np.asarray(v, dtype=float)
        if value.shape != (self.dimension,):
            raise ValueError("unexpected tangent coordinate shape")
        return value

    def restrict(self, v):
        return np.asarray(v).real

    def encode(self, value):
        return self.frame.encode(_transform(value, _COORDS.conj())).real

    def decode(self, v):
        return _transform(self.frame.decode(self.lift(v)), _COORDS.T)

    def project(self, value):
        return self.decode(self.encode(value))


def make_space(state):
    return Space(state)


def _real_operator(operators):
    """Real part of a complex MPO, using a two-state real/imaginary rail."""
    out = []
    for j, a in enumerate(operators):
        u, v = a.real, a.imag
        if len(operators) == 1:
            block = u.copy()
        elif j == 0:
            block = np.concatenate((u, v), axis=-1)
        elif j == len(operators) - 1:
            block = np.concatenate((u, -v), axis=0)
        else:
            block = np.concatenate(
                (np.concatenate((u, v), axis=-1), np.concatenate((-v, u), axis=-1)),
                axis=0,
            )
        out.append(block)
    return out


def _encode_real(frame, operators, value):
    """Real-BLAS version of the standard two-sweep operator/frame contraction."""
    from galerkin_sylvester_tdvp.witness_anchor_preconditioner import _open_right

    width = frame.width
    right_tiles = [None] * len(frame.complements)
    suffix = np.ones((1, 1, 1))
    for j in range(frame.n - 1, width - 2, -1):
        if width == 1:
            right_tiles[j] = suffix.transpose(1, 2, 0).reshape(-1, suffix.shape[0])
        if width == 2 or j > 0:
            tile = _open_right(operators[j], value.tensors[j], suffix)
            if width == 2:
                right_tiles[j - 1] = tile.reshape(-1, 4 * tile.shape[-1])
            if j >= width:
                suffix = np.tensordot(
                    frame.right.tensors[j].real, tile, axes=((1, 2), (2, 3))
                )
    coords = np.empty(frame.dimension)
    prefix = np.ones((1, 1, 1))
    for j, (complement, right_tile) in enumerate(zip(frame.complements, right_tiles)):
        op, a = operators[j], value.tensors[j]
        env = np.tensordot(prefix, a, axes=(2, 0))
        tile = np.tensordot(env, op, axes=((1, 2), (0, 2)))
        left_tile = tile.transpose(0, 2, 3, 1).reshape(4 * prefix.shape[0], -1)
        local = left_tile @ right_tile
        coords[frame.offsets[j] : frame.offsets[j + 1]] = (
            complement.real.T @ local
        ).ravel()
        if j < len(frame.complements) - 1:
            left_basis = frame.left.tensors[j].real.reshape(left_tile.shape[0], -1)
            prefix = (left_basis.T @ left_tile).reshape(
                left_basis.shape[1], op.shape[-1], a.shape[-1]
            )
    return coords


def sylvester_action(space, state):
    """Prepare K(v)=B*{X,Bv} with real arithmetic for a real Hermitian frame.

    Operator bonds double while complex arithmetic is removed. This is useful
    for repeated projected actions; the direct source retains its existing
    contraction, whose larger auxiliary bond did not consistently benefit.
    """
    from ..projected import _LEFT

    operators = _real_operator(
        [np.einsum("asb,ist->aitb", a, _LEFT) for a in state.tensors]
    )
    frame = space.frame
    for a in (*frame.left.tensors, *frame.right.tensors, *frame.complements):
        if np.linalg.norm(np.imag(a)) > 1e-12 * max(np.linalg.norm(a), 1e-300):
            raise ValueError("real Hermitian tangent frame required")

    def apply(v):
        y = frame.decode(v)
        y.tensors = [a.real for a in y.tensors]
        return 2 * _encode_real(frame, operators, y)

    return apply


def _physical_real(state, cap=None):
    """Represent Re(X) in a real physical gauge, with the existing root cap."""
    out = tn.MPS(state.n, max_bond=2 * state.bond_dimension())
    out.tensors = []
    for j, a in enumerate(state.tensors):
        u, v = a.real, a.imag
        if state.n == 1:
            z = u.copy()
        elif j == 0:
            z = np.concatenate((u, v), axis=2)
        elif j == state.n - 1:
            z = np.concatenate((u, -v), axis=0)
        else:
            z = np.concatenate(
                (np.concatenate((u, v), axis=2), np.concatenate((-v, u), axis=2)),
                axis=0,
            )
        out.tensors.append(z)
    out.center = state.n - 1
    return tn.compress(out, cap or state.bond_dimension(), tolerance=1e-13)[0]


def round_real_symmetric(state, cap):
    """Explicit even-Y projection and charge-preserving real Pauli TT-SVD.

    This preserves both Hermiticity and physical reality at finite cap. It is a
    model-symmetry projection, not an equivalent compression for arbitrary X.
    """
    from ..root_only_certified.ring_tt import Train, rounded

    pauli, _ = _pauli(state)
    symbols = np.array([0, 0, 1, 0])
    qs = (
        [np.zeros(1, int)]
        + [np.repeat(np.arange(2), a.shape[-1]) for a in pauli.tensors[:-1]]
        + [np.zeros(1, int)]
    )
    cores = []
    for j, a in enumerate(pauli.tensors):
        z = np.zeros((len(qs[j]), 4, len(qs[j + 1])))
        for sector in (0, 1):
            ix = np.flatnonzero(qs[j] == sector)
            if not len(ix):
                continue
            for p, charge in enumerate(symbols):
                iy = np.flatnonzero(qs[j + 1] == (sector ^ charge))
                if len(iy):
                    z[:, p, :][np.ix_(ix, iy)] = a[:, p, :]
        cores.append(z)
    projected, loss = rounded(
        Train(cores, qs), cap, tol=1e-13, normalize=False, charges=symbols
    )
    length = float(np.linalg.norm(projected.a[-1]))
    if not length > 0 or not np.isfinite(length):
        raise ArithmeticError("zero or nonfinite real-symmetric projection")
    projected.a[-1] /= length
    out = tn.MPS(state.n, max_bond=cap)
    out.tensors = [np.einsum("ps,apb->asb", _COORDS, a) for a in projected.a]
    out.center = state.n - 1
    out.reality_charges = projected.q
    return out


def real_support(state, cap):
    """Optional real-symmetric dark-support retraction with measured displacement.

    Returns (root, total_displacement, details). Reality is an exact physical
    symmetry of this pump, but numerical roots can violate it. The projection
    is therefore explicit and measured, never described as an equivalent kernel.
    """
    from factor_tdvp.tangent_solver import mpo
    from ..vacuum_spatial_tdvp.pump_spatial import empty_dark

    real = _physical_real(state, max(cap, state.bond_dimension()))
    reality_displacement = tn.distance(state, real)
    p = empty_dark(state.n)
    xp = tn.compress(mpo.multiply(real, p), max(2 * cap, 8), tolerance=1e-13)[0]
    pxp = tn.compress(mpo.multiply(p, xp), max(2 * cap, 8), tolerance=1e-13)[0]
    out = round_real_symmetric(pxp, cap)
    distance = tn.distance(state, out)
    return out, float(distance), dict(reality_displacement=float(reality_displacement))
