"""Re-evaluate all force backends on the same saved tensors and right-hand side."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq, solve_sylvester

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo, tn
from transition_tdvp.davidson import davidson_force
from transition_tdvp.davidson_mpo import davidson_force_mpo
from transition_tdvp.method_a import preconditioned_force
from transition_tdvp.projected import projected_force
from .diagnostics import odd_mask, sector_metrics
from .solvers import exact_ambient_force, _dense_galerkin, _solve_spectrum, make_frame, dense_columns

RESULTS = Path(__file__).with_name("results")
TINY_NORM = 1e-14


def _norm(x):
    return float(np.linalg.norm(x))


def _distance(a, b):
    return dict(abs=_norm(a-b), relative=_norm(a-b)/max(_norm(b), TINY_NORM))


def _restore(npz, name):
    n = int(npz["n"])
    tensors = [npz[f"{name}{j}"] for j in range(n)]
    root = tn.MPS(n, max_bond=max(max(t.shape[0], t.shape[-1]) for t in tensors))
    root.tensors = tensors
    root.center = n-1
    return root


def freeze_compare(root, rhs, *, rtol=1e-7, maxiter=100, include_mpo=True,
                   native_rhs=None, hybrid_anchor=None, measure_sector=False):
    x, n = matrix(root), root.n
    if abs(np.linalg.norm(x)-1) > 1e-9:
        raise ValueError("closed-form radial comparisons require a normalized checkpoint")
    rhs_mpo = matrix_to_mpo(rhs, n)
    f, ai = exact_ambient_force(x, rhs)
    b = dense_columns(make_frame(root))
    spec = {}
    f2, gi = _dense_galerkin(x, rhs, b, 1e-12, True, spec)
    projected_lsmr, li = projected_force(root, rhs_mpo, rtol=rtol, maxiter=maxiter)
    f3 = matrix(projected_lsmr)
    levels, u = np.linalg.eigh((x+x.conj().T)/2)
    null = abs(levels[:,None]+levels[None,:]) <= ai["threshold"]
    flat_null = abs(spec["levels"]) <= gi["threshold"]

    def project(y):
        return (b @ (b.conj().T @ y.ravel()).real).reshape(x.shape)

    def radial(y):
        return y-x*np.vdot(x,y).real

    def legacy(y):
        force_mpo = matrix_to_mpo(y,n)
        projected = matrix(tn.tangent_project_two(root,force_mpo))
        return projected, projected - x*tn.overlap(root,force_mpo).real

    f1 = project(f)
    p0, k0 = legacy(f)
    audits = dict(F1_F2=_distance(f1,f2), F2_F3=_distance(f3,f2),
                  F1_F2_common_radial=_distance(radial(f1),radial(f2)),
                  F2_F3_common_radial=_distance(radial(f3),radial(f2)),
                  E0_EII_stored_velocity=_distance(k0,f2),
                  frame_projection_vs_legacy=_distance(p0,f1))
    records = {}
    def add(key, y, info, before_project):
        v = project(y)
        full_res = x @ y + y @ x-rhs
        p_res = x @ v + v @ x-rhs
        coords = (b.conj().T @ y.ravel()).real
        spectral_coords = spec["basis"].T @ coords
        data = dict(audit={k:i for k,i in info.items() if k not in ("history","residual_history")},
                    norm=_norm(y), radial_overlap=float(np.vdot(x,y).real),
                    ambient_F_error=_distance(y,f), frame_F1_error=_distance(v,f1),
                    frame_F2_error=_distance(v,f2), ambient_null_gauge_norm=_norm((u.conj().T @ y @ u)[null]),
                    tangent_null_gauge_norm=_norm(spectral_coords[flat_null]),
                    off_frame_norm=_norm(y-v), ambient_residual=_norm(full_res),
                    frame_residual=_norm((b.conj().T @ full_res.ravel()).real),
                    after_projection_ambient_residual=_norm(p_res),
                    after_projection_frame_residual=_norm((b.conj().T @ p_res.ravel()).real))
        p, actual = (v, y)
        if before_project:
            p, actual = legacy(y)
            data.update(legacy_projected_error=_distance(p,p0), actual_velocity_vs_E0=_distance(actual,k0),
                        tt_export_error=_norm(matrix(matrix_to_mpo(y,n))-y),
                        legacy_frame_difference=_norm(p-v))
        else:
            data["actual_velocity_vs_EII"] = _distance(y,f2)
        if measure_sector:
            data["sector"] = dict(inverted=sector_metrics(y), frame=sector_metrics(v),
                                  native_tangent=sector_metrics(p), used_velocity=sector_metrics(actual))
            even = ~odd_mask(n)
            step = .1  # half of the common SWSSB dt=.2
            data["sector"].update(even_mass_linear_rate=float(2*np.vdot(x[even],actual[even]).real),
                                  even_mass_quadratic_coefficient=float(_norm(actual[even])**2),
                                  directional_probe_h=step,
                                  directional_even_fraction=sector_metrics(x+step*actual)["even_weight"])

        records[key] = data

    add("exact_ambient",f,ai,True)
    add("exact_projected",f2,gi,False)
    add("LSMR",f3,li,False)
    davidson, di = davidson_force(x,rhs,rtol=rtol,maxiter=maxiter)
    add("Davidson",davidson,di,True)
    pcg, pi = preconditioned_force(root,rhs,rtol=rtol,maxiter=maxiter)
    add("PCG",matrix(pcg),pi,True)
    if hybrid_anchor is not None:
        from .witness import hybrid_force
        proposal, report = hybrid_force(x, rhs, hybrid_anchor)
        add("hybrid_anchor_Aplus", proposal, report, True)
    native = None
    if native_rhs is not None:
        actual, ai_native = projected_force(root,native_rhs,rtol=rtol,maxiter=maxiter)
        native = dict(rhs_delta=_distance(matrix(native_rhs),rhs), velocity_delta=_distance(matrix(actual),f3),
                      status=ai_native["status"], iterations=ai_native["iterations"])
    if include_mpo:
        fm, mi = davidson_force_mpo(root,rhs_mpo,work_bond=16,maxiter=40,space=8,degree=4,rtol=rtol)
        add("Davidson_MPO",matrix(fm),mi,True)

    sensitivity=[]
    for cutoff in (1e-14,1e-10):
        trial, ti = exact_ambient_force(x,rhs,cutoff=cutoff)
        co, ci = _solve_spectrum(spec["levels"],spec["rhs"],cutoff)
        gt = (b @ (spec["basis"] @ co)).reshape(x.shape)
        sensitivity.append(dict(cutoff=cutoff,ambient_nullity=ti["nullity"],
                                ambient_null_source=ti["null_source_norm"],
                                ambient_force_change=_distance(trial,f),
                                projected_nullity=ci["nullity"], projected_null_source=ci["null_source_norm"],
                                projected_force_change=_distance(gt,f2)))
    independent = None
    if n <= 4:
        eye = np.eye(len(x))
        # C-order vectorization: left multiply -> X ⊗ I, right -> I ⊗ Xᵀ.
        direct = np.kron(x,eye) + np.kron(eye,x.T)
        ref, _, rank, _ = lstsq(direct,rhs.ravel(),cond=1e-12,lapack_driver="gelsd")
        independent = dict(backend="dense_kronecker_svd",rank=int(rank),error=_distance(f,ref.reshape(x.shape)))
    elif ai["nullity"] == 0:
        coefficient = (x+x.conj().T)/2
        ref = solve_sylvester(coefficient,coefficient,(rhs+rhs.conj().T)/2)
        independent = dict(backend="schur_bartels_stewart", error=_distance(f,ref),
                           ambient_residual=_norm(coefficient@ref+ref@coefficient-rhs))
    return dict(dimension=b.shape[1], ambient_dimension=x.size, rhs_norm=_norm(rhs),
                exact_ambient=ai, exact_projected=gi, comparisons=audits,
                sector=(dict(root=sector_metrics(x),rhs=sector_metrics(rhs),
                             source_even_trace=float(np.diag(rhs)[~odd_mask(n)].real.sum()))
                        if measure_sector else None),
                force_backends=records, cutoff_sensitivity=sensitivity, independent=independent, native_II_roundoff=native)


def process_snapshot(path):
    with np.load(path) as state:
        root = _restore(state,"x")
        fields = {k:state[k].item() for k in ("n","chi","model","time","arm","kind","rtol","maxiter")}
        from transition_tdvp.benchmarks import get_model
        from transition_tdvp.swssb_relaxation import UniformOddStart
        from .references import IndependentDensity
        from .trajectory import _square_rhs
        model = (UniformOddStart(fields["n"],.44) if fields["model"]=="swssb" else
                 get_model(fields["model"],fields["n"],None))
        fields["anchor_time"] = state["anchor_time"].item()
        # Only the A+ predictor has access to this physical anchor.
        anchor = IndependentDensity(model).at(fields["anchor_time"])
        result = freeze_compare(root,state["rhs"],rtol=fields["rtol"],maxiter=fields["maxiter"],
                                native_rhs=_square_rhs(model,root),hybrid_anchor=anchor,
                                measure_sector=fields["model"]=="swssb")
    return dict(**fields, snapshot=path.name, **result)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots",type=Path,default=RESULTS/"snapshots")
    parser.add_argument("--output",type=Path,default=RESULTS/"frozen_forces.jsonl")
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    files = sorted(args.snapshots.glob("*.npz"))
    if not files:
        raise ValueError("generate the frozen snapshots first")
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("w") as out:
        for row in pool.map(process_snapshot,files):
            out.write(json.dumps(row,allow_nan=False)+"\n")
            out.flush()


if __name__ == "__main__":
    main()
