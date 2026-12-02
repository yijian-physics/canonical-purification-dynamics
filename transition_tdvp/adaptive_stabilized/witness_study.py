"""Reproduce the nonlinear witness and strict hybrid studies, with finite-chain scoring."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import gzip
import json
from pathlib import Path
import time
import numpy as np
from ..benchmarks import get_model
from ..swssb_relaxation import UniformOddStart
from ..exact_solver_comparison.diagnostics import Scorer, odd_mask
from ..exact_solver_comparison.references import IndependentDensity
from ..exact_solver_comparison.witness import frozen_witness, witness_oracle, _negative, _trace_norm, _round
from .strict_hybrid import HybridConfig, strict_run
from .witness import fit_guard

OUT=Path(__file__).with_name('results')
SNAP=OUT.parents[1]/'exact_solver_comparison'/'results'/'snapshots'


def write(path, data):
    with path.open('w') as f:
        for r in data:
            f.write(json.dumps(r,allow_nan=False)+'\n')


def configurations():
    for name in ('s120','fermion','swssb'):
        for tol in (1e-3,1e-5):
            for backend in ('anchor','newton'):
                levels=((8,8,16),) if name=='swssb' else ((16,16,16),)
                yield name,tol,backend,levels
    yield 'swssb',1e-3,'newton',((8,4,16),)
    yield 'swssb',1e-3,'newton',((8,4,16),(8,8,16))
    for tol in (1e-3,1e-5):
        yield 'swssb',tol,'newton',((4,4,8),)
        yield 'swssb',tol,'newton',((4,4,8),(8,8,16))


def strict_case(spec, *, resume=False):
    name,tol,backend,levels=spec
    model = UniformOddStart(6,.44) if name=='swssb' else get_model(name,4,None)
    targets = IndependentDensity(model)
    obs=np.linspace(0,8,41) if name=='swssb' else np.r_[0.,np.geomspace(.001,.5,49)]
    cfg=HybridConfig(tol,levels,newton=backend=='newton')
    label=f"{name}_{tol:g}_{backend}_"+"-".join(str(l[0]) for l in levels)
    if any(ch != cx for cx,ch,_ in levels):
        label += '_h'+'-'.join(str(l[1]) for l in levels)
    trace=OUT/'strict'/f'{label}.jsonl.gz'
    summary=trace.with_suffix('').with_suffix('.json')
    if resume and summary.exists() and trace.exists():
        return json.loads(summary.read_text())
    scorers={level[0]:Scorer(model,level[0]) for level in levels}
    def observe(t,x,h,level):
        return scorers[level[0]].score(t,x,h)
    start=time.perf_counter()
    result=strict_run(model,name,targets,obs,cfg,observe)
    elapsed=time.perf_counter()-start
    rows=result.pop('records')
    accepted=[r for r in rows if r['accepted']]
    failed=[r for r in rows if not r['accepted']]
    last=accepted[-1]
    assert all(r['bound']<=tol for r in accepted)
    assert all(r['metrics']['cp_error'] <= r['bound']+1e-10 for r in rows)
    record=dict(case=label,model=name,independent_propagator=targets.kind,**asdict(cfg),**result,
                elapsed_s=elapsed,accepted_steps=len(accepted)-1,rejected_attempts=len(failed),
                requested_checkpoints=len(obs),certified_checkpoints=sum(r['requested'] for r in accepted),
                peak_accepted_cp=max(r['metrics']['cp_error'] for r in accepted),
                attained_bound=last['bound'],attained_cp=last['metrics']['cp_error'],
                final_cp=last['metrics']['cp_error'] if result['status']=='completed' else None,
                final_bound=last['bound'] if result['status']=='completed' else None,
                first_rejected_time=failed[0]['time'] if failed else None,
                offline_final_schmidt_floor=scorers[levels[-1][0]].representation(obs[-1])['chi_error_floor'],
                attained_level=last['level'])
    trace.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(trace,'wt') as f:
        for r in rows:
            f.write(json.dumps(r,allow_nan=False)+'\n')
    summary.write_text(json.dumps(record,allow_nan=False)+'\n')
    print(label,record['status'],record['accepted_steps'],record['rejected_attempts'],record['attained_time'],
          record['attained_bound'],flush=True)
    return record


def _repair_comparison(x, h, chi, ref):
    values,u=np.linalg.eigh(x)
    methods={'factor':h@h.conj().T, 'absolute':(u*abs(values))@u.conj().T,
             'positive_part':(u*np.maximum(values,0.))@u.conj().T}
    result={}
    for name,raw in methods.items():
        rounded=_round(raw,chi)
        levels={'proposal':raw,'compressed':rounded}
        if np.linalg.norm(rounded)>1.e-14:
            levels['normalized']=rounded/np.linalg.norm(rounded)
        result[name]={k:dict(negative_norm=_negative(z),density_trace_move=_trace_norm(z@z-x@x),
                             cp_error=float(np.linalg.norm(z-ref)),norm=float(np.linalg.norm(z)))
                      for k,z in levels.items()}
    return result


def analyze_file(path):
    with np.load(path) as v:
        if 'h' not in v or str(v['arm'])=='A0': return []
        x,h=v['x'],v['h']
        name,n,chi,t=str(v['model']),int(v['n']),int(v['chi']),float(v['time'])
        rtol, maxiter=float(v['rtol']),int(v['maxiter'])
    model=UniformOddStart(n,.44) if name=='swssb' else get_model(name,n,None)
    ref=Scorer(model,chi).reference(t)[1]  # scoring only
    # The held-out cases are fermion snapshots; no polynomial or guard choices
    # use any snapshot's future reference. All comparisons use the same raw X,H.
    baseline=frozen_witness(x,h,chi,rtol=rtol,maxiter=maxiter)
    odd=odd_mask(n) if name=='swssb' else None
    forbidden=(lambda candidate: float(np.linalg.norm(candidate[~odd,:])**2 / np.linalg.norm(candidate)**2)) if odd is not None else None
    rec=[]
    for ch in sorted(set([chi,min(2*chi,4**(n//2))])):
        for solver in (('davidson','exact','projected','exact_projected') if ch==chi else ('davidson','exact')):
            _, factor, info=fit_guard(x,h,chi,ch,tol=1e-4,solver=solver,mode='passive',restart=True,
                                      rtol=rtol,maxiter=maxiter)
            xp,_,active=fit_guard(x,h,chi,ch,tol=1e-4,solver=solver,mode='active',restart=True,forbidden=forbidden,
                                  rtol=rtol,maxiter=maxiter)
            row=dict(snapshot=path.name,model=name,time=t,chi_x=chi,chi_h=ch,backend=solver,
                     held_out=name=='fermion',raw_cp=float(np.linalg.norm(x-ref)),**witness_oracle(x,ch),
                     fit=info,active=active,active_cp=float(np.linalg.norm(xp-ref)),
                     repairs=_repair_comparison(x,factor,chi,ref))
            if ch==chi:
                row['same_input_previous_fit']=baseline[solver]['fitted_distance']
                row['same_input_increment']=baseline['increments']['projected' if 'projected' in solver else 'ambient']
            rec.append(row)
    return rec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('strict','frozen'))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--resume',action='store_true',help='reuse completed strict cases on disk')
    opts=p.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        if opts.mode=='strict':
            write(OUT/'strict_summary.jsonl',pool.map(partial(strict_case,resume=opts.resume),configurations()))
        else:
            write(OUT/'adaptive_frozen_witness.jsonl',(r for batch in pool.map(analyze_file, sorted(SNAP.glob('*.npz'))) for r in batch))


if __name__=='__main__':
    main()
