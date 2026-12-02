"""Save identical numerical states and tensor gauges for force and witness comparisons."""
from pathlib import Path
import argparse
import numpy as np

from factor_tdvp.tangent_solver import matrix
from transition_tdvp.benchmarks import get_model
from transition_tdvp.evolution import Settings, initial_pair, advance_root, davidson_step
from transition_tdvp.swssb_relaxation import UniformOddStart

RESULTS = Path(__file__).with_name("results")


def snapshot(path, model, name, arm, t, value, incoming_h, fitted_h, cfg, kind, anchor_time=None):
    x = matrix(value)
    fields = dict(model=name, arm=arm, kind=kind, time=t, anchor_time=t if anchor_time is None else anchor_time,
                  n=value.n, chi=cfg.chi,
                  maxiter=cfg.maxiter, rtol=cfg.rtol, x=x, rhs=model.rhs(x @ x))
    if incoming_h is not None:
        fields.update(h=matrix(incoming_h), fitted_h=matrix(fitted_h))
    for prefix, state in (("x", value), ("h", incoming_h)):
        if state is not None:
            fields.update({f"{prefix}{i}": core for i, core in enumerate(state.tensors)})
    np.savez_compressed(path / f"{name}_{arm}_{kind}_{t:.7f}.npz", **fields)


def run(path):
    path.mkdir(exist_ok=True, parents=True)
    for name, arm, times, indices, cfg, model in (
        ("swssb", "I", np.linspace(0,8,41), {1,25,26,28,40}, Settings("I",4), UniformOddStart(6,.44)),
        ("swssb", "A0", np.linspace(0,8,41), {35}, Settings("A",4), UniformOddStart(6,.44)),
        ("s120", "II", np.geomspace(.001,.5,49), {1,33,34,35,48}, Settings("II",16),
         get_model("s120",4,None)),
        ("fermion","I",np.geomspace(.001,.5,49), {0,48}, Settings("I",16),
         get_model("fermion",4,None)),
        ("fermion","I",np.geomspace(.001,.5,49), {24}, Settings("I",2),
         get_model("fermion",4,None))):
        x,h=initial_pair(model,cfg)
        if times[0]:
            x,h,_=advance_root(model,x,h,times[0],cfg)
        if 0 in indices:
            snapshot(path,model,name,arm,times[0],x,h,h,cfg,"seed")
        for i, dt in enumerate(np.diff(times),1):
            old_h=h
            stages = []
            if name=="swssb" and arm=="I" and i in (26,28):
                # Rebuild only the two smooth stages of the recorded interval.
                # Compare its endpoint to the actual accepted step below.
                check, _ = davidson_step(model,x,dt,cfg.chi,rtol=cfg.rtol,maxiter=cfg.maxiter,
                                         before_stage=lambda elapsed,stage: stages.append(stage))
            observe = (lambda stage, audit: stages.append(stage)) if name=="s120" and i in (33,34) else None
            x,h,step=advance_root(model,x,h,dt,cfg,on_projected_stage=observe)
            if stages:
                if len(stages)!=2 or "opening" in step:
                    raise RuntimeError("expected an accepted smooth midpoint")
                if name=="swssb" and np.linalg.norm(matrix(check)-matrix(x)) > 1e-12:
                    raise RuntimeError("saved midpoint does not reproduce the recorded endpoint")
                snapshot(path,model,name,arm,times[i-1]+dt/2,stages[1],old_h,old_h,cfg,"midpoint",anchor_time=times[i-1])
            if i in indices:
                snapshot(path,model,name,arm,times[i],x,old_h,h,cfg,"endpoint")
            if i>=max(indices):
                break



if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=RESULTS/"snapshots")
    run(parser.parse_args().output)
