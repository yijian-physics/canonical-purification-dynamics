"""Transition tests with independent endpoints, CMI profiles and Schmidt floors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .coherent import make_fermion, make_s120
from .auxiliary_spin import make_auxiliary_spin
from .evolution import Settings, evolve, herm, matrix, psd_root, tn
from .swssb import make_swssb


@lru_cache(maxsize=20)
def get_model(name, n, alpha):
    if name == "auxiliary_spin":
        return make_auxiliary_spin(n)
    if name == "swssb":
        return make_swssb(n, alpha)
    if name == "fermion":
        return make_fermion(n)
    if name == "s120":
        return make_s120(n)
    raise ValueError("unknown model")


def representation_floor(root, n, chi):
    paired = tn.to_interleaved(root, n)
    tails = []
    for cut in range(1, n):
        singular = np.linalg.svd(paired.reshape(4**cut, -1), compute_uv=False)
        tails.append(np.linalg.norm(singular[chi:]))
    return float(max(tails, default=0.))


def score(model, t, x, chi):
    reference = model.reference(t)
    root = (model.reference_root(t) if hasattr(model, "reference_root") else psd_root(reference))
    rho = herm(x @ x)
    predicted, exact = model.observables(rho / np.trace(rho).real), model.observables(reference)
    errors = {w: abs(z - exact["cmi"][w]) for w, z in predicted["cmi"].items()}
    eig = np.linalg.eigvalsh(herm(x))
    return dict(cp_error=float(np.linalg.norm(x-root)), density_error=float(np.linalg.norm(rho-reference)),
                trace_error=float(abs(np.trace(rho)-1)), negative_root_norm=float(np.linalg.norm(np.minimum(eig, 0))),
                root_hermiticity=float(np.linalg.norm(x-x.conj().T)), chi_error_floor=representation_floor(root, model.n, chi),
                observed=predicted, reference=exact, cmi_error_max=max(errors.values(), default=0.))


def run_case(model_name, method, n, chi, start, stop, steps, rtol=1e-7, maxiter=100,
             witness_steps=3, alpha=None, precondition=True, bridge=True):
    model = get_model(model_name, n, alpha)
    cfg = Settings(method, chi, rtol, maxiter, witness_steps, precondition)
    row = dict(model=model_name, n=n, alpha=alpha, start=start, stop=stop, steps=steps, **asdict(cfg))
    row.update(bridge=bridge, precondition=method == "A" or (method == "I" and precondition),
               preconditioner=("repository_product" if method == "A" else
                               "davidson_jacobi" if method == "I" and precondition else "none"),
               witness_steps=witness_steps if method != "A" else 0)
    trace = []
    started = perf_counter()
    def compact(solve):
        return {k:v for k,v in solve.items() if k not in ("history", "residual_history")}

    def record(x, info):
        witness = dict(info["witness"])
        if "linear_solves" in witness:
            witness["linear_solves"] = [compact(s) for s in witness["linear_solves"]]
        entry = dict(time=info["time"], force=[compact(s) for s in info["solves"]],
                     witness=witness)
        for field in ("opening", "opening_checks", "null_forcing", "detected_at", "preparation"):
            if field in info:
                entry[field] = info[field]
        trace.append(entry)
    times = np.linspace(start, stop, steps + 1)
    x, _ = evolve(model, times, cfg, on_step=record, bridge=bridge)
    row["seconds"] = perf_counter()-started
    row.update(score(model, stop, matrix(x), chi))
    row.update(history=trace, endpoint_time=trace[-1]["time"], bond=x.bond_dimension(),
               opening_events=sum("opening" in h for h in trace),
               preparation_opening="opening" in trace[0].get("preparation",{}),
               inner_flags=sum(s.get("status","converged") != "converged" for h in trace for s in h["force"]),
               force_iterations=sum(s.get("iterations",0) for h in trace for s in h["force"]))
    return row


def grid(group):
    cases = []
    def add(model, n, chi, start, stop, steps, methods=("A","I","II"), **opts):
        for method in methods:
            cases.append(dict(model_name=model, method=method, n=n, chi=chi, start=start,
                              stop=stop, steps=steps, **opts))
    if group == "coherent":
        for model in ("fermion", "s120"):
            for t in (.001, .02, .25):
                # Relative time windows keep proximity to onset separate from
                # the number of time steps per local time scale.
                add(model, 4, 16, t, 2*t, 4)
                add(model, 4, 4, t, 2*t, 4)
            for steps in (2, 8):
                add(model, 4, 16, .02, .04, steps)
            for tol, iterations in ((1e-5, 60), (1e-9, 240)):
                add(model, 4, 16, .02, .04, 4, ("A","I","II"), rtol=tol, maxiter=iterations)
            add(model, 4, 16, .02, .04, 4, ("I",), precondition=False)
    elif group == "onset":
        for model in ("fermion", "s120"):
            for bridge in (False, True):
                add(model, 4, 16, 0., .002, 4, bridge=bridge)
    elif group == "swssb_size_controls":
        for alpha in (.15, .44):
            for tol in (1e-7, 1e-9):
                add("swssb", 8, 8, 0., .5, 2, ("II",), alpha=alpha, rtol=tol, maxiter=500)
        for steps in (2, 4):
            add("swssb", 8, 16, 0., .5, steps, alpha=.44)
    elif group == "swssb_size":
        for alpha in (.15, .44, .8):
            for chi in (4, 8):
                add("swssb", 8, chi, 0., .5, 2, alpha=alpha)
    elif group == "swssb":
        for alpha in (.15, .35, .44, .55, .8):
            for chi in (4, 8):
                add("swssb", 6, chi, 0., 1., 4, alpha=alpha)
        for steps in (2, 8):
            add("swssb", 6, 8, 0., 1., steps, alpha=.44)
        for tol, iterations in ((1e-5,60),(1e-9,240)):
            add("swssb", 6, 8, 0., 1., 4, ("A","I","II"), alpha=.44, rtol=tol, maxiter=iterations)
        add("swssb", 6, 8, 0., 1., 4, ("I",), alpha=.44, precondition=False)
    else:
        raise ValueError("unknown grid")
    return cases


def _run(case):
    return run_case(**case)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("coherent","swssb","swssb_size","swssb_size_controls","onset"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cases = grid(args.group)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("w") as handle:
        for row in pool.map(_run, cases):
            handle.write(json.dumps(row, allow_nan=False)+"\n")
            handle.flush()


if __name__ == "__main__":
    main()
