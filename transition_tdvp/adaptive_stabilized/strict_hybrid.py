"""Strict hybrid A+. Incoming physical anchors and endpoint densities are explicit inputs."""
from collections import deque
from dataclasses import dataclass
import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from scalable_cp_witness import factor_to_root
from ..coherent import _spin_at, _CREATE
from ..davidson import herm
from ..evolution import psd_root
from ..exact_solver_comparison.diagnostics import odd_operator_retract, odd_mask
from ..exact_solver_comparison.solvers import exact_ambient_force
from ..exact_solver_comparison.trajectory import Case, ARMS, velocity
from ..exact_solver_comparison.witness import (
    _anchor_spectrum, _anchor_power, _certificate, _density_spectrum, _defect, _round)
from ..rank_opening import opening_probe, confirm_opening, opening_step
from ..swssb import SWSSBModel


@dataclass(frozen=True)
class HybridConfig:
    tolerance: float
    levels: tuple  # (root, factor, working) caps, in increasing order
    newton: bool = False
    passes: int = 6
    max_depth: int = 4
    max_attempts: int = 400


def _storage(model, name):
    if isinstance(model, SWSSBModel):
        odd=odd_mask(model.n)
        def store(a, cap):
            if np.linalg.norm(a[np.ix_(odd,odd)]) < 1.e-30:
                return np.zeros_like(a)
            return herm(matrix(odd_operator_retract(herm(a), cap, normalize=False)[0]))
        return store
    if name == 'fermion':
        n = model.n
        create = sum(((-1.)**j/np.sqrt(n))*_spin_at(n,j,_CREATE,True) for j in range(n))
        empty = np.eye(2**n) - (create @ create.conj().T).toarray()
        # These strict cases use full root/factor bonds. A restricted cut can
        # disturb the nonlocal invariant; every final certificate remains global.
        return lambda a, cap: _round(herm(empty @ a @ empty), cap)
    return _round


def _normalized(a):
    return a / np.linalg.norm(a)


def _rebuild(h, level, store):
    cx, ch, _ = level
    hm = matrix_to_mpo(h, (len(h)-1).bit_length(), ch)
    scaled, x, _ = factor_to_root(hm, cx)
    return _normalized(store(matrix(x), cx)), store(matrix(scaled), ch)


def _predict(model, name, x, h, dt, incoming_density, level, store):
    cx, ch, _ = level
    cfg = Case(name, "A+", model.n, cx, 1, dt)
    xm = matrix_to_mpo(x, model.n, cx)
    stage = xm
    logs = []
    for j in range(2):
        probe = opening_probe(model, stage, dt if not j else dt/2)
        if probe['trigger']:
            confirmation = confirm_opening(model, xm, dt)
            logs.append(dict(stage=j, probe=probe, confirm=confirmation))
            if confirmation['confirmed']:
                event_x, event_h, event = opening_step(model, xm, matrix_to_mpo(h,model.n,ch),
                                                      dt, max(cx,ch), probe=probe if not j else None)
                return _normalized(store(matrix(event_x),cx)), store(matrix(event_h),ch), dict(opening=event, probes=logs)
        k, audit = velocity(model, stage, cfg, ARMS['A+'], None, incoming_density)
        logs.append(dict(stage=j, force_residual=audit['full_residual_abs']))
        candidate = _normalized(store(herm(x+(dt/2 if j==0 else dt)*matrix(k)), cx))
        if j == 0:
            stage = matrix_to_mpo(candidate, model.n, cx)
    return candidate, h, dict(probes=logs)


def _correct(x0, h0, pred, hpred, target, incoming_density, level, cfg, store):
    cx, ch, work = level
    ae, au = _anchor_spectrum(incoming_density)
    fit_anchor = _anchor_power(ae,au,-.125)
    corr_anchor = _anchor_power(ae,au,-.375)
    eig, u, floor = _density_spectrum(target)
    def audit(x,h):
        return _certificate(x,h,target,eig,u,floor)
    x, h, info = x0, h0, audit(x0,h0)
    warm_bound = info["bound"]
    fitted = hpred
    fit_dist = _defect(pred, fitted)
    for _ in range(3):
        delta = .5 * fit_anchor @ (pred-fitted@fitted) @ fit_anchor
        trial = store(fitted+store(delta,work),ch)
        d = _defect(pred,trial)
        if d >= fit_dist:
            break
        fitted, fit_dist = trial, d
    pi = audit(pred, fitted)
    used = pi['bound'] < info['bound']
    if used:
        x,h,info = pred,fitted,pi
    trials = []
    for backend in (('anchor','newton') if cfg.newton else ('anchor',)):
        for i in range(cfg.passes):
            if info['bound'] <= cfg.tolerance:
                break
            residual = herm(target - x @ x)
            if backend == 'anchor':
                direction = .25 * corr_anchor @ residual @ corr_anchor
            else:
                # Newton for the composite rho=(HH†)^2 using two linear
                # Sylvester equations at the current candidate. No target root.
                dx, _ = exact_ambient_force(x, residual)
                direction, _ = exact_ambient_force(h, herm(x - h@h + store(dx,work)))
            direction = store(herm(direction),work)
            for eta in (1.,.5,.25):
                trial = store(h+eta*direction,ch)
                if np.linalg.norm(trial) <= 1e-14:
                    continue
                nx,nh = _rebuild(trial,level,store)
                ni = audit(nx,nh)
                good = ni['bound'] < info['bound']
                trials.append(dict(backend=backend,i=i,eta=eta,bound=ni['bound'],improved=good))
                if good:
                    x,h,info = nx,nh,ni
                    break
            else:
                break
    return x,h,dict(info,warm_bound=warm_bound,predictor_bound=pi['bound'],
                    used_predictor=used, trials=trials, level=level)


def strict_run(model, name, targets, times, cfg, observe=None):
    """Run a strict transactional hybrid. Observer receives copies for scoring only."""
    times = tuple(map(float,times))
    if (not np.isfinite(cfg.tolerance) or cfg.tolerance<=0 or not cfg.levels or
            cfg.max_attempts<1 or cfg.max_depth<0 or cfg.passes<0):
        raise ValueError("invalid strict budget")
    for level in cfg.levels:
        if len(level)!=3 or any(v<1 or int(v)!=v for v in level):
            raise ValueError("positive integer root, factor and work caps required")
    if any(b<a for first,second in zip(cfg.levels,cfg.levels[1:]) for a,b in zip(first,second)):
        raise ValueError("adaptive bond levels must be nondecreasing")
    if not times or times[0]!=0 or np.any(np.diff(times)<=0):
        raise ValueError("increasing observation times starting at zero required")
    store = _storage(model,name)
    cx,ch,_ = cfg.levels[0]
    x = _normalized(store(psd_root(model.initial_density),cx))
    h = store(psd_root(psd_root(model.initial_density)),ch)
    t, level_index = 0., 0
    rho = targets.at(0.)
    eig,u,floor = _density_spectrum(rho)
    info = _certificate(x,h,rho,eig,u,floor)
    def score(time,x,h,level):
        return None if observe is None else observe(time,x.copy(),h.copy(),level)
    initial=dict(start=0.,time=0.,accepted=info['bound']<=cfg.tolerance,
                 requested=True,level=cfg.levels[0],bound=info['bound'],metrics=score(0.,x,h,cfg.levels[0]))
    records=[initial]
    queue=deque((v,0) for v in times[1:])
    attempts=0
    while initial['accepted'] and queue and attempts<cfg.max_attempts:
        end,depth = queue.popleft()
        incoming = targets.at(t)
        target = targets.at(end)
        # The full accepted (x,h,t,level_index) tuple is committed only in
        # the certified branch. Each retry rebuilds its predictor at that cap.
        best = None
        levels = []
        for idx in range(level_index,len(cfg.levels)):
            level = cfg.levels[idx]
            predicted,warm_h,predinfo = _predict(model,name,x,h,end-t,incoming,level,store)
            nx,nh,audit = _correct(x,h,predicted,warm_h,target,incoming,level,cfg,store)
            levels.append(dict(audit, prediction=predinfo))
            if best is None or audit['bound'] < best[2]['bound']:
                best = nx,nh,audit,idx
            if audit['bound'] <= cfg.tolerance:
                break
        nx,nh,audit,idx=best
        accepted = audit['bound']<=cfg.tolerance
        attempts+=1
        records.append(dict(start=t,time=end,depth=depth,requested=end in times,accepted=accepted,
                            level=cfg.levels[idx],checked_levels=levels,bound=audit['bound'],
                            gap_free_bound=audit['gap_free_bound'],full_rank_bound=audit['full_rank_bound'],
                            metrics=score(end,nx,nh,cfg.levels[idx])))
        if accepted:
            x,h,t,level_index=nx,nh,end,idx
        elif depth < cfg.max_depth:
            queue.appendleft((end,depth+1))
            queue.appendleft(((end+t)/2,depth+1))
        else:
            break
    return dict(status='completed' if t==times[-1] and initial['accepted'] else 'budget_exhausted',
                requested_time=times[-1],attained_time=t,records=records)
