"""Compare root-only MPO-Davidson intervals on three models after common finite openings."""
import argparse
import json
from pathlib import Path

import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from .coherent import make_fermion, make_s120
from .davidson_mpo import davidson_force_mpo, davidson_step_mpo, davidson_witness_mpo
from .evolution import psd_root
from .swssb import make_swssb
from .physical_mpo import MPOCheckpoint, davidson_interval, finite_chain_opening


def check(n, start, step, precondition, model_name="s120", range_preserving=False):
    if model_name == "swssb":
        model = make_swssb(n, .44)
    elif model_name == "s120":
        model = make_s120(n)
    elif model_name == "fermion":
        model = make_fermion(n)
    else:
        raise ValueError("unknown model")
    initial = psd_root(model.initial_density)
    x = matrix_to_mpo(initial, n)
    h = matrix_to_mpo(psd_root(initial), n)
    startup = None
    if start > 0:
        prepared, info = davidson_interval(MPOCheckpoint(0., x, h), model.mpo_rhs, start, 16,
                                           opening=finite_chain_opening(model))
        if info["status"] != "opening":
            raise RuntimeError("expected a finite opening from the coherent product input")
        x, h = prepared.root, prepared.witness
        initial = matrix(x)
        startup = dict(backend=info["opening"]["channel_backend"],
                       confirmation=info["opening"]["confirmation"])
    options = dict(rtol=1e-7, space=8, maxiter=40, work_bond=16, degree=4,
                   precondition=precondition, range_preserving=range_preserving)
    candidate, diagnostics = davidson_step_mpo(x, model.mpo_rhs, step, 16, **options)
    _, witness = davidson_witness_mpo(candidate, h, 16, **options)
    exact = (model.reference_root(start + step) if model_name == "fermion"
             else psd_root(model.reference(start + step)))
    audit = {}
    if model_name == "fermion":
        # Independent measurement of the dark-mode gauge at the first stage.
        eigenvalues, u = np.linalg.eigh(initial)
        kernel = u[:, eigenvalues < 1e-12 * np.max(eigenvalues)]
        rhs = model.rhs(initial @ initial)
        f, _ = davidson_force_mpo(x, matrix_to_mpo(rhs, n), **options)
        gauge = kernel.conj().T @ matrix(f) @ kernel
        audit = dict(initial_kernel_dimension=kernel.shape[1],
                     initial_kernel_force_norm=float(np.linalg.norm(gauge)),
                     initial_total_force_norm=float(np.linalg.norm(matrix(f))),
                     initial_kernel_forcing=float(np.linalg.norm(kernel.conj().T @ rhs @ kernel)))
    return dict(model=model_name, alpha=getattr(model, "alpha", None), **audit,
                n=n, initial_time=start, dt=step, chi=16, startup=startup, **options,
                force_iterations=[s["iterations"] for s in diagnostics["solves"]],
                force_status=[s["status"] for s in diagnostics["solves"]],
                full_force_residuals=[s["full_residual"] for s in diagnostics["solves"]],
                witness_force_status=[s["status"] for s in witness["solves"]],
                witness_force_iterations=[s["iterations"] for s in witness["solves"]],
                witness_force_residuals=[s["full_residual"] for s in witness["solves"]],
                cp_error=float(np.linalg.norm(matrix(candidate) - exact)),
                witness_distances=witness["history"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for model_name in ("s120", "fermion", "swssb"):
            for n in (3, 4):
                intervals = ((.02, .01), (.4, .1)) if model_name != "swssb" else ((0., .1),)
                for start, step in intervals:
                    modes = [(False, False), (True, False)]
                    if model_name == "fermion":
                        modes.append((True, True))
                    for precondition, range_preserving in modes:
                        row = check(n, start, step, precondition, model_name, range_preserving)
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
