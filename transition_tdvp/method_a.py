"""Method A with the repository's marginal-product Sylvester preconditioner.

The finite-chain comparison uses the untruncated ambient matrix algebra in
the same restarted PCG recurrence as mpo_cp_force.pcg_force. Its proposal
is W R W, with W the tensor product of normalized inverse fourth roots of
the single-site density marginals measured on the current root. The 1e-12
local population floor and restart every 12 updates are inherited from
scalable_cp_witness/code/mpo_cp_force.py. The model-specific preparation
anchors in scalable_cp_witness.py are a separate repository variant.

The state takes two-site TDVP midpoint steps with the original polar
retraction followed by Hermitian rounding at the same bond. The singular
PSD case fixes the kernel-kernel gauge on both RHS and preconditioner. Each
reported residual is recomputed on the entire physical equation.
"""
import numpy as np
from scipy.linalg import qr

from factor_tdvp.baseline import _legacy_module
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, mpo, tn
from cp_accuracy_refinement import hermitian_round


def _product_weight(state):
    """Materialize the existing product preconditioner at the small-chain size."""
    weight = np.array([[1.]])
    for local in mpo.product_preconditioner(state):
        weight = np.kron(weight, local)
    return weight


def preconditioned_force(root, rhs, *, rtol=1e-7, atol=1e-12, maxiter=100):
    """Apply product-preconditioned CG on the compatible range and audit the full source."""
    if not (0 < rtol < 1 and atol >= 0 and maxiter >= 1):
        raise ValueError("invalid PCG tolerance or iteration budget")
    a = matrix(root)
    x = (a + a.conj().T)/2
    b = np.asarray(rhs)
    if b.shape != x.shape:
        raise ValueError("mismatched Sylvester coefficient and source")
    if not np.isfinite(x).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite Sylvester coefficient or source")
    if np.linalg.norm(a-x) > 1e-10 or np.linalg.norm(b - b.conj().T) > 1e-10 * max(1., np.linalg.norm(b)):
        raise ValueError("Method A needs a Hermitian coefficient and source")
    b = (b + b.conj().T)/2
    # PCG for a singular PSD X fixes the kernel-kernel gauge. Congruence can
    # mix this gauge into the search direction, including for compatible b.
    q, r, _ = qr(x, mode="economic", pivoting=True)
    pivots = np.abs(np.diag(r))
    rank = np.count_nonzero(pivots > 1e-12 * pivots.max())
    kernel = q[:, rank:]

    def on_range(v):
        if kernel.shape[1] == 0:
            return v
        return v - kernel @ (kernel.conj().T @ v @ kernel) @ kernel.conj().T

    target = on_range(b)
    size = float(np.linalg.norm(b))
    null_forcing = float(np.linalg.norm(b - target))
    compatible_norm = float(np.linalg.norm(target))
    tolerance = max(atol, rtol * size)
    weight = _product_weight(root)

    def precondition(residual):
        return on_range(weight @ residual @ weight)

    def apply(force):
        return x @ force + force @ x

    force = np.zeros_like(x)
    if compatible_norm > tolerance:
        force, info = mpo.restarted_pcg(force, lambda v: target - apply(v), apply, precondition,
                                        lambda v, p, t: v + t*p, np.vdot, np.linalg.norm,
                                        compatible_norm, tolerance/compatible_norm, maxiter)
        force = on_range((force + force.conj().T)/2)
    else:
        info = dict(iterations=0, curvature_failure=False, history=[], residual=0.)
    residual = float(np.linalg.norm(apply(force) - b))
    if null_forcing > tolerance:
        status = "incompatible_kernel"
    elif residual <= tolerance:
        status = "converged"
    elif info["curvature_failure"]:
        status = "curvature_failure"
    else:
        status = "iteration_limit" if info["iterations"] == maxiter else "residual_above_tolerance"
    info.update(status=status, preconditioner="one_site_marginal_product", restart_every=12,
                full_residual=residual / max(size, np.finfo(float).tiny), residual_abs=residual,
                null_forcing=null_forcing, numerical_rank=int(rank))
    return matrix_to_mpo(force, root.n), info


def method_a_step(model, x, dt, chi, *, rtol=1e-7, maxiter=100, on_stage=None):
    """Use the repository two-site midpoint and polar retraction with preconditioned forces."""
    if dt <= 0 or not np.isfinite(dt) or not isinstance(chi, (int, np.integer)) or chi < 1:
        raise ValueError("expected a positive step and integer bond cap")
    legacy = _legacy_module()
    polar = legacy.polar_retractor(x.n, chi)

    def retract(raw):
        trial, audit = polar(raw)
        # A complex TT cut at degenerate singular values can lose Hermiticity.
        # Enforce Hermiticity in real Pauli coordinates at the same bond.
        trial = hermitian_round(trial, chi, normalize=True)
        return trial, audit

    def force(elapsed, root):
        if on_stage is not None:
            on_stage(elapsed, root)
        a = matrix(root)
        return preconditioned_force(root, model.rhs(a @ a), rtol=rtol, maxiter=maxiter)

    end, audit = tn.midpoint_step(x, 0., dt, force, chi, retract=retract, mode="two")
    return end, [audit["force1"], audit["force2"]]
