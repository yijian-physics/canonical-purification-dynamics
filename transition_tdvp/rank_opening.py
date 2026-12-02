"""Detect and bridge numerical support openings of a finite-chain root.

Only the current root, witness and generator are needed. The bridge applies
one finite channel to X², discards the temporary operator, and resolves signs
using positive support information. No density state survives this call.
"""
import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from cp_accuracy_refinement import hermitian_round
from .davidson import herm


def _positive_spectrum(value):
    eig, u = np.linalg.eigh(herm(value))
    scale = float(np.max(abs(eig)))
    cutoff = 4 * np.finfo(float).eps * scale
    if eig[0] < -max(64 * len(eig) * np.finfo(float).eps * scale, 1e-15):
        raise ArithmeticError("finite-channel action has a resolved negative density eigenvalue")
    return np.where(eig > cutoff, eig, 0.), u


def _finite_channel(model, x, dt):
    """Evaluate exp(dt L)[X²] once, with an optional finite Kraus provider.

    The portable backend sums dt^k L^k(X²)/k! at a fixed input. Doubling the
    number of slabs stabilizes cancellation on stiff intervals. This local
    series is a finite-dimensional numerical action, not a CPTP construction.
    The endpoint spectrum is checked separately before selecting its root.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("opening interval must be positive and finite")
    kraus = getattr(model, "opening_kraus", None)
    if kraus is not None:
        factors = [k @ x for k in kraus(dt)]
        if not factors:
            raise ValueError("empty Kraus family")
        z = np.concatenate(factors, axis=1)
        u, s, _ = np.linalg.svd(z, full_matrices=False)
        # Preserve newly opened root-scale weights when Kraus factors are
        # supplied. Forming ZZ† would lose very small root amplitudes.
        s[s <= 4 * np.finfo(float).eps * s[0]] = 0.
        order = np.argsort(s)
        return s[order]**2, u[:, order], dict(channel_backend="kraus_svd", channel_apps=0)

    initial = herm(x @ x)
    apps = 0
    for subdivision in range(11):
        pieces = 2**subdivision
        h = dt / pieces
        current = initial
        stable = True
        for _ in range(pieces):
            term = current
            partial = current.copy()
            last_norm = np.linalg.norm(current)
            scale = max(np.finfo(float).tiny, last_norm)
            for k in range(1, 65):
                term = (h/k) * model.rhs(term)
                apps += 1
                term_norm = np.linalg.norm(term)
                if not np.isfinite(term_norm) or term_norm > 8*scale:
                    stable = False
                    break
                partial = partial + term
                if term_norm <= 2*np.finfo(float).eps * scale and term_norm <= last_norm:
                    break
                last_norm = term_norm
            else:
                stable = False
            if not stable:
                break
            current = herm(partial)
        if stable:
            eig, u = _positive_spectrum(current)
            return eig, u, dict(channel_backend="finite_generator_action", channel_apps=apps,
                                channel_subdivisions=pieces)
    raise ArithmeticError("finite-channel series failed to resolve the requested interval")


def _support(x, rank_rtol):
    values, u = np.linalg.eigh(herm(x))
    cutoff = rank_rtol * np.max(abs(values))
    return values, u, abs(values) <= cutoff


def _kernel_block(model, x, null):
    derivative = herm(model.rhs(herm(x @ x)))
    block = herm(null.conj().T @ derivative @ null)
    return derivative, block


def opening_probe(model, x, dt=None, *, rank_rtol=1e-12):
    """Inspect numerical root support and the physical kernel-block forcing.

    If first-order forcing vanishes but support rotates, an optional finite
    duration resolves delayed population separately from a rank-preserving
    rotation. Absolute eigenvalues give the support of a signed input's X².
    """
    if not np.isfinite(rank_rtol) or not 0 <= rank_rtol < 1:
        raise ValueError("invalid root support threshold")
    if dt is not None and (not np.isfinite(dt) or dt <= 0):
        raise ValueError("probe interval must be positive and finite")
    a = herm(matrix(x))
    values, u, zero = _support(a, rank_rtol)
    rank = int(np.count_nonzero(~zero))
    info = dict(trigger=False, reason="full_rank" if rank == len(a) else "compatible_kernel",
                rank=rank, kernel_dimension=len(a)-rank, root_rank_rtol=rank_rtol,
                null_forcing=0., opening_trace_rate=0., support_rotation=0.)
    if rank == len(a):
        return info
    null = u[:, zero]
    derivative, block = _kernel_block(model, a, null)
    # Allow absolute roundoff in L(X²) as well as a relative residual:
    # gain and loss can cancel even at a nonzero stationary state. Unit
    # time is the generator-rate unit of the benchmark models.
    floor = 64 * np.finfo(float).eps * len(a) * max(np.linalg.norm(derivative), np.linalg.norm(a)**2)
    forcing = float(np.linalg.norm(block))
    rotation = float(np.linalg.norm(null.conj().T @ derivative @ u[:, ~zero]))
    info.update(null_forcing=forcing, opening_trace_rate=float(np.trace(block).real),
                support_rotation=rotation, rate_resolution=float(floor))
    if forcing > floor:
        minimum = np.linalg.eigvalsh(block)[0]
        if minimum < -floor:
            raise ArithmeticError("resolved negative kernel forcing for the physical generator")
        info.update(trigger=True, reason="first_order")
    elif dt is not None and (rotation > floor or dt * (forcing + rotation) > floor
                             or getattr(model, "opening_kraus", None) is not None):
        eig, _, action = _finite_channel(model, a, dt)
        # Rotation changes the null eigenvectors but cannot change the number
        # of nonzero eigenvalues. Compare sorted endpoint weights, not Q rho Q.
        change = _rank_change(values, eig, action, rank_rtol)
        info["delayed_root_tail"] = change["resolved_new_root_tail"]
        if change["rank_after_resolved"] > change["rank_before_resolved"]:
            reason = "finite_kraus_tail" if action["channel_backend"] == "kraus_svd" else "delayed"
            info.update(trigger=True, reason=reason)
    return info


def branch_scores(values, vectors, factor):
    """Sign-flip penalties in the supplied endpoint eigenbasis.

    Flipping +s_j to -s_j adds 4 s_j <u_j|HH†|u_j> to the squared distance.
    The penalties add for an arbitrary pattern of signs. Zero is a tie.
    """
    root_values = np.sqrt(values)
    weights = np.sum(abs(factor.conj().T @ vectors)**2, axis=0)
    return 4 * root_values * weights


def select_opening_signs(trial, vectors, factor, resolution):
    """Compare each sign of a Hermitian endpoint root with a PSD witness."""
    weights = np.sum(abs(factor.conj().T @ vectors)**2, axis=0)
    # Distance² of the mirror candidate minus distance² of the trial.
    margin = 4 * trial * weights
    selected = np.where(margin < 0., -trial, trial)
    ties = abs(margin) <= resolution
    selected[ties] = abs(trial[ties])
    return selected, ties


def opening_step(model, x, h, dt, chi, *, probe=None, rank_rtol=1e-12):
    """Return the canonical opening, seeded factor (if carried), and endpoint audit.

    The leading opened block of X scales as dt**(1/2)*sqrt(B). Therefore H
    needs dt**(1/4)*B**(1/4) on that block. A witness with a blind direction
    ties its two signs. The PSD finite-channel root resolves every such tie.
    A separate audit measures the sign actually retained after fixed-bond
    compression.
    """
    if not isinstance(chi, (int, np.integer)) or chi < 1:
        raise ValueError("expected a positive integer MPO bond")
    probe = opening_probe(model, x, rank_rtol=rank_rtol) if probe is None else probe
    a = herm(matrix(x))
    values, u, zero = _support(a, probe["root_rank_rtol"])
    null = u[:, zero]
    if h is None:
        # An event-local witness when a method carries no factor on smooth
        # segments. It has exactly zero weight on the previous kernel.
        old = (u * np.sqrt(np.where(zero, 0., abs(values)))) @ u.conj().T
    else:
        old = herm(matrix(h))
    seeded = old
    if null.shape[1]:
        _, block = _kernel_block(model, a, null)
        rates, directions = np.linalg.eigh(block)
        old_support = np.eye(len(a)) - null @ null.conj().T
        seeded = old_support @ old @ old_support
        floor = probe.get("rate_resolution", 0.)
        rates = np.where(rates > floor, rates, 0.)
        opened = null @ directions
        seeded += (opened * (dt * rates)**.25) @ opened.conj().T

    eig, basis, channel = _finite_channel(model, a, dt)
    if np.sum(eig) <= 0:
        raise ArithmeticError("empty finite-channel output")
    raw_h = hermitian_round(matrix_to_mpo(herm(seeded), x.n), chi)
    stored_h = matrix(raw_h)
    root_values = np.sqrt(eig)
    gaps = branch_scores(eig, basis, stored_h)
    # H H† is positive, hence its mode weights are nonnegative. Strictly
    # positive gaps select the + candidate; unresolved ties use the same +
    # sign by the physical principal-root rule. No witness is squared into X.
    occupied = root_values > 0
    score_floor = 64 * np.finfo(float).eps * max(np.linalg.norm(a)**2, np.max(gaps))
    decided = occupied & (gaps > score_floor)
    continuity = np.diag(basis.conj().T @ a @ basis).real
    trial = np.where(continuity < 0., -root_values, root_values)
    selected, ties = select_opening_signs(trial, basis, stored_h, score_floor)
    raw_root = herm((basis * selected) @ basis.conj().T)
    seed_witness_distance = float(np.linalg.norm(raw_root - stored_h @ stored_h.conj().T))

    # Higher-order channel populations can be absent from the first-order
    # fourth-root seed. Once the branch is fixed, extend H on its blind
    # subspace using the positive compression of the finite-channel root.
    # This only changes H. It gives later linear witness updates some support.
    _, factor_basis, blind = _support(stored_h, rank_rtol)
    filled = 0
    if np.any(blind):
        q = factor_basis[:, blind]
        sub_values, sub_basis = np.linalg.eigh(herm(q.conj().T @ raw_root @ q))
        keep = sub_values > rank_rtol * np.max(root_values)
        filled = int(np.count_nonzero(keep))
        if filled:
            extra = q @ sub_basis[:, keep]
            next_h = stored_h + (extra * np.sqrt(sub_values[keep])) @ extra.conj().T
            raw_h = hermitian_round(matrix_to_mpo(herm(next_h), x.n), chi)
            stored_h = matrix(raw_h)
    root = hermitian_round(matrix_to_mpo(raw_root, x.n), chi, normalize=True)
    stored = herm(matrix(root))
    eig_stored = np.linalg.eigvalsh(stored)
    w = stored_h @ stored_h.conj().T
    old_gaps = branch_scores(eig, basis, old)
    info = dict(**channel, rank_before=probe["rank"], rank_finite_channel=int(occupied.sum()),
                rank_after=int(np.count_nonzero(abs(eig_stored) > rank_rtol*np.max(abs(eig_stored)))),
                null_forcing=probe["null_forcing"], reason=probe["reason"],
                trace_drift=float(abs(np.sum(eig)-np.linalg.norm(a)**2)),
                stored_root_move=float(np.linalg.norm(stored-raw_root)),
                stored_negative_norm=float(np.linalg.norm(np.minimum(eig_stored, 0.))),
                stored_min=float(eig_stored[0]),
                witness_distance=float(np.linalg.norm(stored-w)),
                first_order_witness_distance=seed_witness_distance, witness_support_fill=filled,
                witness_sign_flips=int(np.count_nonzero((trial < 0.) & ~ties)),
                principal_tie_fallback=int(np.count_nonzero(ties & occupied)),
                old_witness_ties=int(np.count_nonzero(occupied & (old_gaps <= score_floor))),
                seeded_witness_ties=int(np.count_nonzero(occupied & ~decided)),
                witness_decided_modes=int(decided.sum()), branch_score_resolution=float(score_floor),
                witness_selected_min_gap=float(np.min(gaps[decided])) if np.any(decided) else 0.)
    return root, raw_h if h is not None else None, info


def _rank_change(old_values, eig, action, rank_rtol):
    """Count old and new modes against one backend-resolvable eigenvalue scale."""
    size = len(old_values)
    peak = max(float(np.max(eig)), float(np.max(abs(old_values)))**2)
    eps = np.finfo(float).eps
    if action["channel_backend"] == "kraus_svd":
        # The Kraus backend works with singular values on the root scale.
        channel_floor = (8 * size * eps)**2 * peak
    else:
        # Diagonalizing a density introduces absolute eigenvalue errors at
        # the density scale, even if some incoming root weights are smaller.
        channel_floor = 64 * size * eps * peak
    floor = max(channel_floor, rank_rtol**2 * peak)
    old_rank = int(np.count_nonzero(abs(old_values) > np.sqrt(floor)))
    new_rank = int(np.count_nonzero(eig > floor))
    tail = eig[:size-old_rank]
    return dict(rank_before_resolved=old_rank, rank_after_resolved=new_rank,
                raw_new_root_tail=float(np.sqrt(np.sum(tail))),
                resolved_new_root_tail=float(np.sqrt(np.sum(tail[tail > floor]))),
                density_resolution=float(floor), root_rank_floor=float(np.sqrt(floor)))


def confirm_opening(model, x, dt, *, rank_rtol=1e-12):
    """Confirm physical rank growth from the accepted root at spectral resolution.

    The force iteration tolerance does not govern the rank of the state.
    Otherwise a sequence of individually small but physically resolved
    openings could remain stuck on the old support for arbitrarily many steps.
    """
    if not np.isfinite(rank_rtol) or not 0 <= rank_rtol < 1:
        raise ValueError("invalid root support threshold")
    a = herm(matrix(x))
    values, basis, zero = _support(a, rank_rtol)
    rank = int(np.count_nonzero(~zero))
    if rank == len(a):
        return dict(confirmed=False, reason="accepted_root_full_rank", rank_before=rank,
                    rank_before_resolved=rank, rank_after_resolved=rank, raw_new_root_tail=0.,
                    resolved_new_root_tail=0., density_resolution=None, root_rank_floor=None)
    eig, _, action = _finite_channel(model, a, dt)
    change = _rank_change(values, eig, action, rank_rtol)
    confirmed = change["rank_after_resolved"] > change["rank_before_resolved"]
    reason = "resolved_rank_increase" if confirmed else "no_resolved_rank_increase"
    if confirmed and change["rank_after_resolved"] <= rank:
        # An old weakly occupied mode can cross the common threshold, also
        # after its subspace rotates. For a CP map the support of Phi(rho)
        # depends only on supp(rho). Uniformly weight the old occupied modes
        # in a secondary channel probe so all old directions are resolvable.
        # This probe supplies rank information only, never data for X or H.
        occupied = basis[:, ~zero]
        balanced_root = (occupied @ occupied.conj().T) / np.sqrt(rank)
        balanced, _, probe = _finite_channel(model, balanced_root, dt)
        old_balanced = np.where(zero, 0., 1 / np.sqrt(rank))
        balanced_rank = _rank_change(old_balanced, balanced, probe, rank_rtol)
        confirmed = balanced_rank["rank_after_resolved"] > rank
        change["balanced_rank_after"] = balanced_rank["rank_after_resolved"]
        change["balanced_density_resolution"] = balanced_rank["density_resolution"]
        change["balanced_channel_apps"] = probe["channel_apps"]
        if not confirmed:
            reason = "existing_support_became_resolvable"
    return dict(confirmed=confirmed, rank_before=rank, reason=reason, **change, **action)
