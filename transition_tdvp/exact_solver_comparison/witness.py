"""Small-chain positive-witness experiments.

The root-only functions have no access to a physical trajectory. The hybrid
endpoint takes an independently propagated density, computes its defect and
compares witness bounds in the order used by scalable_cp_witness.run.
"""
import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from cp_accuracy_refinement import hermitian_round
from scalable_cp_witness import factor_to_root
from ..davidson import davidson_force, herm
from ..projected import projected_force


def _n(a):
    return (len(a) - 1).bit_length()


def _round(a, chi):
    return herm(matrix(hermitian_round(matrix_to_mpo(herm(a), _n(a)), chi)))


def _positive_factor(h, chi):
    # h has already undergone a factor-bond truncation. Reuse the original
    # normalized HH† -> stored root operation, including its second TT cut.
    hm = matrix_to_mpo(h, _n(h), chi)
    scaled, root, _ = factor_to_root(hm, chi)
    return herm(matrix(root)), herm(matrix(scaled))


def _defect(x, h):
    return float(np.linalg.norm(x - h @ h.conj().T))


def _negative(x):
    return float(np.linalg.norm(np.minimum(np.linalg.eigvalsh(herm(x)), 0.)))


def _trace_norm(a):
    return float(np.sum(np.abs(np.linalg.eigvalsh(herm(a)))))


def _outside(x, allowed):
    if allowed is None:
        return None
    return float(np.linalg.norm(x[~np.asarray(allowed, dtype=bool)])**2 / np.linalg.norm(x)**2)


def _linear(h, b, chi, solver, rtol, maxiter):
    if solver == 'davidson':
        return davidson_force(h, b, rtol=rtol, maxiter=maxiter)
    if solver == 'exact':
        from .solvers import exact_ambient_force
        return exact_ambient_force(h, b)
    hm = matrix_to_mpo(h, _n(h), chi)
    if solver == 'projected':
        inc, audit = projected_force(hm, matrix_to_mpo(b, _n(b)), rtol=rtol, maxiter=maxiter)
        return matrix(inc), audit
    if solver == 'exact_projected':
        from .solvers import exact_projected_force
        return exact_projected_force(hm, b)
    raise ValueError(f"unknown witness solver {solver}")


def _fit(x, h, chi, solver, rtol, maxiter, updates):
    if int(updates) != updates or updates < 0 or not 0 < rtol < 1 or maxiter < 1:
        raise ValueError("invalid witness budget")
    distance = _defect(x, h)
    history, solves, accepted_lengths = [distance], [], []
    tolerance = max(1e-12, rtol * np.linalg.norm(x))
    for _ in range(updates):
        if distance <= tolerance:
            break
        b = herm(x - h @ h.conj().T)
        dh, audit = _linear(h, b, chi, solver, rtol, maxiter)
        linear_residual = h @ dh + dh @ h - b
        solves.append(dict(status=audit.get('status'), iterations=audit.get('iterations'),
                           residual_abs=float(np.linalg.norm(linear_residual)),
                           projected_residual_abs=audit.get('projected_residual_abs')))
        for eta in (1., .5, .25, .125, .0625, .03125):
            proposal = _round(h + eta * dh, chi)
            new_distance = _defect(x, proposal)
            if new_distance < distance * (1. - 10*np.finfo(float).eps):
                h, distance = proposal, new_distance
                history.append(distance)
                accepted_lengths.append(eta)
                break
        else:
            break
    return h, dict(initial_distance=history[0], fitted_distance=distance, fit_history=history,
                   linear_solves=solves, step_lengths=accepted_lengths, solver=solver,
                   fit_status='converged' if distance <= tolerance else 'inexact')


def witness_endpoint(raw, h, chi, *, solver='davidson', active=False, odd=None,
                     rtol=1e-7, maxiter=100, updates=3):
    """Fit H to X. In active mode test a reconstructed root against fixed safeguards.

    A repair requires a resolved negative component, actual post-rounding
    reductions in both negativity and witness distance, physical trace-norm
    displacement <= 0.01, and no increase in known forbidden-sector weight
    above its old value plus 1e-12. A rejected proposal retains the raw root
    and the newly fitted monitoring factor.
    """
    raw, h = np.asarray(raw), herm(np.asarray(h))
    fitted, info = _fit(raw, h, chi, solver, rtol, maxiter, updates)
    info.update(witness_distance=info['fitted_distance'], repair_accepted=False)
    if not active:
        return raw, fitted, dict(info, repair_status='passive')
    old_neg = _negative(raw)
    if old_neg <= 1e-12 or np.linalg.norm(fitted) <= 1e-14:
        return raw, fitted, dict(info, repair_status='positive_within_resolution'
                                 if old_neg <= 1e-12 else 'zero_factor', negative_before=old_neg)
    proposed, scaled = _positive_factor(fitted, chi)
    new_neg = _negative(proposed)
    new_w = _defect(proposed, scaled)
    change = _trace_norm(proposed @ proposed - raw @ raw)
    old_sector, new_sector = _outside(raw, odd), _outside(proposed, odd)
    checks = dict(negativity_improved=new_neg < old_neg - 1e-12,
                  witness_improved=new_w < info['fitted_distance'] - 1e-12,
                  density_change_within_budget=change <= .01,
                  sector_preserved=odd is None or new_sector <= old_sector + 1e-12)
    info.update(safeguards=checks, repair_density_trace_change=change,
                proposed_negative_norm=new_neg, negative_before=old_neg,
                proposed_witness_distance=new_w, sector_before=old_sector, sector_proposed=new_sector,
                proposed_root_change=float(np.linalg.norm(proposed-raw)))
    accepted = all(checks.values())
    info.update(repair_accepted=accepted, repair_status='accepted' if accepted else 'rejected')
    if accepted:
        info['witness_distance'] = new_w
        return proposed, scaled, info
    return raw, fitted, info


def _density_spectrum(rho):
    eig, basis = np.linalg.eigh(herm(rho))
    floor = 64 * len(eig) * np.finfo(float).eps * max(abs(eig))
    if eig[0] < -floor or abs(sum(eig) - 1.) > 1.e-9:
        raise ValueError("hybrid input must be a normalized positive density")
    return eig, basis, floor


def _certificate(x, h, rho, eig, basis, floor):
    e = herm(x @ x - rho)
    gap = np.sqrt(_trace_norm(e))
    w = _defect(x, h)
    linear = None
    if eig[0] > floor:
        linear = float(2*w + np.linalg.norm((e @ basis) / np.sqrt(eig)))
    gap_free = float(2*w + gap)
    return dict(bound=gap_free if linear is None else min(linear, gap_free),
                gap_free_bound=gap_free, full_rank_bound=linear, witness_distance=w,
                density_trace_defect=float(gap**2), inverse_metric_floor=float(floor),
                target_min_eigenvalue=float(eig[0]))


def certificate(x, h, rho):
    """Numerical a posteriori upper bounds for a supplied physical density."""
    eig, basis, floor = _density_spectrum(rho)
    return _certificate(x, h, rho, eig, basis, floor)


def _anchor_spectrum(rho):
    eig, basis, _ = _density_spectrum(rho)
    return .95 * eig + .05 / len(eig), basis


def _anchor_power(eig, basis, exponent):
    return (basis * eig**exponent) @ basis.conj().T


def hybrid_force(x, rhs, anchor_density):
    """Original two proposal predictor, using a regularized incoming density anchor."""
    eig, basis = _anchor_spectrum(anchor_density)
    inv = _anchor_power(eig, basis, -.25)
    f = .5 * (inv @ rhs @ inv)
    r = rhs - x @ f - f @ x
    f = herm(f + .5 * (inv @ r @ inv))
    residual = float(np.linalg.norm(rhs - x @ f - f @ x))
    return f, dict(status='two_anchor_proposals', iterations=2, residual_abs=residual,
                   full_residual_abs=residual, full_residual=residual/max(np.linalg.norm(rhs),1.e-300))


def hybrid_endpoint(previous_x, previous_h, predicted, rho, chi, *, anchor_density,
                    tolerance=1e-5, passes=6):
    """Reference-assisted fixed-grid analogue of the scalable_cp_witness.run loop.

    No future canonical root enters this search. An unmet target carries the
    best trial in the diagnostic trajectory and sets certified=False. The
    original strict driver would reject that interval at its budget.
    """
    if int(passes) != passes or passes < 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid hybrid correction budget")
    ae, au = _anchor_spectrum(anchor_density)
    fit_anchor = _anchor_power(ae, au, -.125)
    correction_anchor = _anchor_power(ae, au, -.375)
    eig, basis, floor = _density_spectrum(rho)
    def audit(x, h):
        return _certificate(x, h, rho, eig, basis, floor)

    x, h = previous_x, previous_h
    info = audit(x, h)
    warm_bound = info['bound']
    fitted = previous_h
    fit_distance = _defect(predicted, fitted)
    fit_history = [fit_distance]
    # Dense full work products translate the original fit_witness congruences.
    for _ in range(3):
        delta = .5 * (fit_anchor @ (predicted - fitted @ fitted.conj().T) @ fit_anchor)
        trial = _round(fitted + delta, chi)
        dist = _defect(predicted, trial)
        if dist >= fit_distance:
            break
        fitted, fit_distance = trial, dist
        fit_history.append(dist)
    prediction = audit(predicted, fitted)
    used_predictor = prediction['bound'] < warm_bound
    if used_predictor:
        x, h, info = predicted, fitted, prediction
    trials = []
    for _ in range(passes):
        if info['bound'] <= tolerance:
            break
        delta = .25 * (correction_anchor @ (rho - x @ x) @ correction_anchor)
        for eta in (1., .5, .25):
            trial_h = _round(h + eta*delta, chi)
            if np.linalg.norm(trial_h) <= 1e-14:
                continue
            new_x, new_h = _positive_factor(trial_h, chi)
            candidate = audit(new_x, new_h)
            improved = candidate['bound'] < info['bound']
            trials.append(dict(eta=eta, bound=candidate['bound'], improved=improved))
            if improved:
                x, h, info = new_x, new_h, candidate
                break
        else:
            break
    passed = info['bound'] <= tolerance
    return x, h, dict(info, status='certified' if passed else 'budget_exhausted',
                      certified=passed, tolerance=tolerance, warm_bound=warm_bound,
                      predictor_bound=prediction['bound'], used_predictor=used_predictor,
                      predictor_fit_history=fit_history, trials=trials,
                      accepted_corrections=sum(t['improved'] for t in trials))


def witness_oracle(x, chi):
    """Unrestricted and attainable TT-SVD witness distances at a fixed candidate."""
    values, u = np.linalg.eigh(herm(x))
    optimal = float(np.linalg.norm(np.minimum(values, 0.)))
    # The separately reported optimum is exact for the unrounded cone projection.
    oracle = (u * np.sqrt(np.maximum(values, 0.))) @ u.conj().T
    rounded = _round(oracle, chi)
    return dict(negative_norm=optimal, oracle_distance=_defect(x, oracle),
                rounded_oracle_distance=_defect(x, rounded),
                oracle_factor_rounding=float(np.linalg.norm(rounded - oracle)))


def frozen_witness(x, h, chi, *, rtol=1e-7, maxiter=100, updates=3, include_projected=True):
    """Compare linear increments and matched damped fits on the same fixed X and H."""
    result = dict(witness_oracle(x, chi), input_distance=_defect(x,h))
    b = herm(x - h @ h.conj().T)
    comparisons = {}
    for exact, iterative in [('exact', 'davidson')] + ([('exact_projected', 'projected')]
                                                        if include_projected else []):
        dh_exact, eq = _linear(h, b, chi, exact, rtol, maxiter)
        dh_iter, iq = _linear(h, b, chi, iterative, rtol, maxiter)
        diff = float(np.linalg.norm(dh_iter - dh_exact))
        label = 'ambient' if exact == 'exact' else 'projected'
        comparisons[label] = dict(increment_difference=diff,
                                  relative_increment_difference=diff / max(1.e-12,np.linalg.norm(dh_exact)),
                                  exact_norm=float(np.linalg.norm(dh_exact)),
                                  iterative_norm=float(np.linalg.norm(dh_iter)),
                                  reference_range_condition=eq.get('condition'),
                                  reference_null_source=eq.get('null_source_norm'),
                                  exact_residual=float(np.linalg.norm(h @ dh_exact + dh_exact @ h - b)),
                                  iterative_residual=float(np.linalg.norm(h @ dh_iter + dh_iter @ h - b)),
                                  exact_projected_residual=eq.get('projected_residual_abs'),
                                  iterative_projected_residual=iq.get('projected_residual_abs'),
                                  iterative_status=iq.get('status'), exact_status=eq.get('status'))
        for solver in (exact,iterative):
            _, _, audit = witness_endpoint(x,h,chi,solver=solver,active=False,rtol=rtol,
                                           maxiter=maxiter,updates=updates)
            result[solver] = audit
    result['increments'] = comparisons
    return result
