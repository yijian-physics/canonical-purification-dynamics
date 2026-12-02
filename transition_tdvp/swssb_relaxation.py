"""Evolve a common uniform odd ensemble toward each Zhang steady state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
import json
from pathlib import Path

import numpy as np

from .benchmarks import score
from .evolution import Settings, evolve, herm, matrix, psd_root
from .swssb import SWSSBModel


class UniformOddStart(SWSSBModel):
    @cached_property
    def initial(self):
        parity = np.array([bin(i).count("1") % 2 for i in range(2**self.n)])
        return parity / parity.sum()


def run(case):
    alpha, method, chi, steps = case
    model = UniformOddStart(6, alpha)
    cfg = Settings(method, chi)
    stop = 8.
    record_times = (0., 1., 2., 4., 6., 8.)
    samples = []
    force_flags = 0
    openings = []
    max_solver_residual = 0.
    max_error = 0.

    def measure(t, x, witness):
        nonlocal max_error
        s = score(model, t, x, chi)
        max_error = max(max_error, s['cp_error'])
        if not np.any(np.isclose(t, record_times, rtol=0, atol=1e-12)):
            return
        rho = herm(x @ x)
        rho /= np.trace(rho).real
        delta = rho - model.stationary_density
        distance = np.linalg.norm(np.linalg.eigvalsh(delta), 1)
        samples.append(dict(time=t, cp_error=s['cp_error'], density_error=s['density_error'],
                            root_error_lower_bound=s['chi_error_floor'], negative_root_norm=s['negative_root_norm'],
                            stationary_trace_norm=float(distance), reference=s['reference'], observed=s['observed'],
                            cmi_error_max=s['cmi_error_max'], witness_distance=witness.get('witness_distance')))

    def record(x, info):
        nonlocal force_flags, max_solver_residual
        if "opening" in info:
            openings.append(dict(time=info["time"], opening=info["opening"], detected_at=info["detected_at"],
                                 confirmation=info["opening_checks"][-1]["confirmation"]))
        for audit in info['solves']:
            force_flags += int(audit.get('status', 'converged') != 'converged')
            r = audit.get('projected_residual', audit.get('full_residual', 0.))
            max_solver_residual = max(max_solver_residual, r)
        measure(info['time'], matrix(x), info['witness'])

    measure(0., psd_root(model.initial_density), {})
    evolve(model, np.linspace(0., stop, steps + 1), cfg, on_step=record)
    return dict(model='swssb_uniform_odd_start', n=model.n, method=method, alpha=alpha, chi=chi,
                dt=stop/steps, stop=stop, steps=steps, rtol=cfg.rtol, maxiter=cfg.maxiter,
                force_flags=force_flags, max_force_solver_relative_residual=max_solver_residual, openings=openings,
                max_cp_error=max_error, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--controls', action='store_true', help='Probe sign loss against rate and time-step controls at bond 4.')
    args = parser.parse_args()
    cases = [(a, method, 8, 40) for a in (.15, .44, .80) for method in ('A', 'I', 'II')]
    cases += [(.44, method, chi, steps) for chi, steps in [(4, 40), (8, 80)] for method in ('A', 'I', 'II')]
    if args.controls:
        cases = [(a, method, 4, steps) for a, steps in ((.15, 40), (.8, 40), (.44, 80), (.44, 160))
                 for method in ('A', 'I', 'II')]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, args.output.open('w') as f:
        for row in pool.map(run, cases):
            f.write(json.dumps(row, allow_nan=False) + '\n')
            f.flush()


if __name__ == '__main__':
    main()
