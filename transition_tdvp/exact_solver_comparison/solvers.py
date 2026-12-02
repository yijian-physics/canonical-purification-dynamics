"""Finite-dimensional spectral controls for the ambient and real Galerkin Sylvester equations."""
import numpy as np
from scipy.linalg import eigh

from factor_tdvp.tangent_solver import matrix
from cp_accuracy_refinement import hermitian_round
from galerkin_sylvester_tdvp.tangent_frame import TangentFrame
from transition_tdvp.davidson import herm
from transition_tdvp.projected import _COORDS, _transform


def _hermitian(value):
    a = np.asarray(value)
    if (a.ndim != 2 or a.shape[0] != a.shape[1] or not np.isfinite(a).all()
            or np.linalg.norm(a-a.conj().T) > 1e-10 * max(1., np.linalg.norm(a))):
        raise ValueError("expected a finite Hermitian matrix")
    return herm(a)


def _solve_spectrum(weights, components, cutoff):
    if not np.isfinite(cutoff) or not 0 < cutoff < 1:
        raise ValueError("expected a relative cutoff between zero and one")
    magnitudes = np.abs(weights)
    peak = float(magnitudes.max())
    threshold = cutoff * peak
    keep = magnitudes > threshold
    coefficients = np.zeros_like(components)
    np.divide(components, weights, out=coefficients, where=keep)
    compatible_floor = float(np.min(magnitudes[keep])) if np.any(keep) else None
    audits = dict(cutoff=float(cutoff), threshold=threshold, operator_norm=peak,
                  retained=int(keep.sum()), nullity=int(keep.size-keep.sum()),
                  smallest_retained=compatible_floor,
                  condition=float(peak/compatible_floor) if compatible_floor else None,
                  null_source_norm=float(np.linalg.norm(components[~keep])),
                  null_gauge_norm=0.)
    return coefficients, audits


def _residual_audit(coefficient, rhs, answer, audit, projected_residual=None):
    absolute = float(np.linalg.norm(coefficient @ answer + answer @ coefficient - rhs))
    size = float(np.linalg.norm(rhs))
    # Status describes the recomputed equations at their original scale.
    residual = absolute if projected_residual is None else projected_residual
    source = size if projected_residual is None else audit["projected_rhs_norm"]
    threshold = max(1e-12, 1e-9 * source)
    if audit["null_source_norm"] > threshold:
        status = "incompatible_kernel"
    else:
        status = "converged" if residual <= threshold else "residual_above_tolerance"
    audit.update(status=status, iterations=0, residual_abs=absolute, full_residual_abs=absolute,
                 full_residual=absolute/max(size, 1e-30), rhs_norm=size)
    return answer, audit


def exact_ambient_force(x, rhs, *, cutoff=1e-12):
    """Spectral pseudoinverse, including opposite-sign null pairs of a signed root."""
    x, rhs = _hermitian(x), _hermitian(rhs)
    if x.shape != rhs.shape:
        raise ValueError("incompatible matrices")
    levels, u = np.linalg.eigh(x)
    sums = levels[:, None] + levels[None, :]
    b = u.conj().T @ rhs @ u
    coefficients, audit = _solve_spectrum(sums, b, cutoff)
    f = herm(u @ coefficients @ u.conj().T)
    # Separate levels individually resolved from the central numerical kernel.
    nonzero = abs(levels) > cutoff * np.max(abs(levels))
    opposite = (np.sign(levels)[:, None] != np.sign(levels)[None, :]) & nonzero[:, None] & nonzero[None, :]
    opposite &= abs(sums) <= audit["threshold"]
    audit.update(backend="ambient_spectral", opposite_sign_null_pairs=int(opposite.sum()),
                 opposite_sign_null_source_norm=float(np.linalg.norm(b[opposite])))
    return _residual_audit(x, rhs, f, audit)


def make_frame(root):
    gauge = hermitian_round(root, root.bond_dimension())
    return TangentFrame(_transform(gauge, _COORDS.conj(), real=True), "two")


def dense_columns(frame):
    """Expand every decode column in matrix ordering using the canonical block factors."""
    n, k = frame.n, frame.dimension
    # Small-system diagnostic. This bound avoids accidental multi-GB arrays.
    if 4**n * k > 8_000_000:
        raise ValueError("explicit Galerkin frame exceeds 8 million complex entries")
    transform = _COORDS.T
    right = [None] * (n+1)
    right[n] = np.ones((1, 1))
    for j in range(n-1, -1, -1):
        core = np.einsum("st,atb->asb", transform, frame.right.tensors[j])
        right[j] = (core @ right[j+1]).reshape(core.shape[0], -1)
    left = np.ones((1, 1))
    b = np.empty((4**n, k), complex)
    for j, q in enumerate(frame.complements):
        rk, width = frame.ranks[j], frame.width
        core = np.einsum("st,atq->asq", transform, q.reshape(rk, 4, -1))
        lq = np.einsum("la,asq->lsq", left, core).reshape(left.shape[0]*4, q.shape[1])
        suffix = right[j+width].T
        if width == 2:
            suffix = np.kron(transform, suffix)
        b[:, frame.offsets[j]:frame.offsets[j+1]] = np.kron(lq, suffix)
        core = np.einsum("st,atb->asb", transform, frame.left.tensors[j])
        left = np.einsum("la,asb->lsb", left, core).reshape(-1, frame.ranks[j+1])
    axes = [*range(0, 2*n, 2), *range(1, 2*n, 2), 2*n]
    return np.ascontiguousarray(b.reshape([2]*(2*n)+[k]).transpose(axes).reshape(4**n, k))


def _dense_galerkin(x, rhs, b, cutoff, verify, spectrum=None):
    dim = len(x)
    tangent = b.T.reshape(-1, dim, dim)
    left_product = x @ tangent
    # Hermitian frame columns imply Re<B_i,X B_j+B_j X> = 2 Re<B_i,X B_j>.
    k = 2 * (b.conj().T @ left_product.reshape(len(tangent),-1).T).real
    target = (b.conj().T @ rhs.ravel()).real
    skew = float(np.linalg.norm(k-k.T))
    s, v = eigh((k+k.T)/2, driver="evd", check_finite=False)
    spectral_rhs = v.T @ target
    if spectrum is not None:
        spectrum.update(levels=s, basis=v, rhs=spectral_rhs)
    coeff, audit = _solve_spectrum(s, spectral_rhs, cutoff)
    coords = v @ coeff
    f = herm((b @ coords).reshape(dim,dim))
    residual = x @ f + f @ x - rhs
    pr = float(np.linalg.norm((b.conj().T @ residual.ravel()).real))
    pn = float(np.linalg.norm(target))
    audit.update(backend="projected_spectral", dimension=len(target), projected_rhs_norm=pn,
                 projected_residual_abs=pr, projected_residual=pr/max(pn,1e-30), operator_asymmetry=skew)
    if verify:
        audit.update(frame_isometry_defect=float(np.linalg.norm(b.conj().T @ b-np.eye(len(target)))),
                     frame_hermiticity_defect=float(np.linalg.norm(tangent-tangent.conj().transpose(0,2,1))))
    return _residual_audit(x, rhs, f, audit, pr)


def exact_projected_force(root, rhs, *, cutoff=1e-12, explicit=False, verify=False):
    """Minimum-norm force in the production two-site real frame, including its radial direction.

    A verified full-dimensional real frame spans all Hermitian matrices. In that
    case ambient spectral inversion is its exact unitary-coordinate equivalent.
    Set explicit=True to construct K even in this case.
    """
    x = _hermitian(matrix(root))
    rhs = _hermitian(matrix(rhs) if hasattr(rhs, "tensors") else rhs)
    frame = make_frame(root)
    if frame.dimension == x.size and not (explicit or verify):
        f, info = exact_ambient_force(x, rhs, cutoff=cutoff)
        info.update(backend="projected_full_frame_ambient_equivalent", dimension=frame.dimension,
                    projected_rhs_norm=info["rhs_norm"], projected_residual_abs=info["residual_abs"],
                    projected_residual=info["full_residual"])
        return f, info
    return _dense_galerkin(x, rhs, dense_columns(frame), cutoff, verify)
