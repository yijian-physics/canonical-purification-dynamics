"""Matched factor fits and certificate slack on unmodified production snapshots."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..benchmarks import get_model
from ..evolution import psd_root
from ..swssb_relaxation import UniformOddStart
from .witness import certificate, frozen_witness
from factor_tdvp.tangent_solver import matrix_to_mpo
from scalable_cp_witness import certify_candidate


def analyze(filename):
    with np.load(filename) as s:
        x, h, fitted = s['x'], s['h'], s['fitted_h']
        chi, n = int(s['chi']), int(s['n'])
        name, arm, time = str(s['model']), str(s['arm']), float(s['time'])
        model = UniformOddStart(n,.44) if name == 'swssb' else get_model(name,n,None)
        rho = model.reference(time)
        positive = (model.reference_root(time) if hasattr(model,'reference_root') else psd_root(rho))
        error = float(np.linalg.norm(x-positive))
        bound = certificate(x,fitted,rho)
        bound.update(actual_cp=error, slack=bound['bound']-error,
                     gap_free_slack=bound['gap_free_bound']-error,
                     full_rank_slack=None if bound['full_rank_bound'] is None else bound['full_rank_bound']-error)
        return dict(snapshot=filename.name, model=name, original_arm=arm, time=time, chi=chi,
                    kind=str(s['kind']), recorded_factor_role=('lagged' if str(s['kind'])=='midpoint' else 'checkpoint'),
                    recorded_witness_distance=float(np.linalg.norm(x-fitted@fitted.conj().T)),
                    production_bound=bound, **frozen_witness(x,h,chi,rtol=float(s['rtol']),maxiter=int(s['maxiter'])))


def certificate_controls():
    """Original MPO audit versus independent dense eigenmode formulas."""
    rho = np.array([[.60, .17j], [-.17j, .40]])
    x = np.array([[-.32, .4], [.4, .79]])
    h = np.array([[.28, .14j], [-.14j, .61]])
    pure = np.diag([1., 0.])
    for name, raw, factor, target in (
            ('full_rank_noncommuting_signed', x/np.linalg.norm(x), h, rho),
            ('singular_wrong_sector', np.diag([0., 1.]), np.diag([0., 1.]), pure),
            ('singular_wrong_sign', -pure, np.zeros((2, 2)), pure),
            ('singular_wrong_sign_and_sector', -np.diag([0., 1.]), h, pure)):
        d = len(raw)
        as_mpo = lambda value: matrix_to_mpo(value, 1)
        # M = d I is the exact inverse of the full-rank auxiliary state I/d.
        old_gap = certify_candidate(as_mpo(raw), as_mpo(factor), as_mpo(target),
                                    as_mpo(d*np.eye(d)), np.sqrt(d), gap_free=True)
        old_linear = None
        if np.min(np.linalg.eigvalsh(target)) > 1.e-12:
            metric = np.linalg.inv(target)
            old_linear = certify_candidate(as_mpo(raw), as_mpo(factor), as_mpo(target),
                                           as_mpo(metric), np.sqrt(np.linalg.norm(metric, 2)))
        info = certificate(raw, factor, target)
        cp = float(np.linalg.norm(raw-psd_root(target)))
        yield dict(case=name, actual_cp=cp, original_gap_free_auxiliary_bound=old_gap,
                   original_linear_bound=old_linear, bound_slack=info['bound']-cp, **info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory=Path(__file__).with_name('results')
    parser.add_argument('--input',type=Path,default=directory/'snapshots')
    parser.add_argument('--out',type=Path,default=directory/'frozen_witness.jsonl')
    parser.add_argument('--certificate-out',type=Path,default=directory/'certificate_controls.jsonl')
    args=parser.parse_args()
    with args.certificate_out.open('w') as stream:
        for row in certificate_controls():
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    filenames=[]
    for filename in sorted(args.input.glob('*.npz')):
        with np.load(filename) as snapshot:
            if str(snapshot['arm']) != 'A0' and 'h' in snapshot:
                filenames.append(filename)
    if not filenames:
        raise ValueError('no input snapshots')
    with args.out.open('w') as stream:
        for f in filenames:
            row=analyze(f)
            stream.write(json.dumps(row,allow_nan=False)+'\n')
            stream.flush()


if __name__ == '__main__':
    main()
