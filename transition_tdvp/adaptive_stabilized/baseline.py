"""Repeat selected trajectories and compare force prescriptions on saved numerical stages."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import argparse
import json

import numpy as np

from factor_tdvp.tangent_solver import matrix, matrix_to_mpo
from ..projected import projected_force
from ..exact_solver_comparison.frozen import process_snapshot, _restore
from ..exact_solver_comparison.summary import read
from ..exact_solver_comparison.trajectory import Case, trajectory
from ..exact_solver_comparison.solvers import exact_projected_force

OUT = Path(__file__).with_name("results")
OLD = OUT.parents[1] / "exact_solver_comparison" / "results"


def cases():
    sw = Case("swssb", "I", 6, 4, 40, 8., alpha=.44)
    s = Case("s120", "II", 4, 16, 48, .5, start=.001)
    for arm in ("I", "A0", "E1", "Ep", "EII", "I-active"):
        yield replace(sw, arm=arm)
    yield replace(sw, alpha=.80)
    yield replace(sw, constraint="diagonal")
    yield replace(sw, constraint="odd_operator")
    for cap, tol in ((100,1e-7),(240,1e-7),(800,1e-9)):
        yield replace(s, maxiter=cap, rtol=tol)
    for arm in ("EII", "II-active"):
        yield replace(s,arm=arm)
    yield replace(s,model="fermion",arm="A0")
    for bridge in (True,False):
        yield Case("fermion","E0",4,16,4,.002,bridge=bridge,maxiter=120)


def replay(c):
    rows=list(trajectory(c))
    original=read(c)
    assert [r["time"] for r in rows] == [r["time"] for r in original]
    keys=["cp_error","density_trace_error","negative_norm","abs_error","cmi_error_max"]
    if c.model=="swssb":
        keys.append("even_weight")
    differences={k:max(abs(r["metrics"][k]-o["metrics"][k]) for r,o in zip(rows,original)) for k in keys}
    return dict(case=c.key(), prior_revision="0ab8b4855f8622e25f3fce004cd78bd27a04b5df",
                endpoint=rows[-1]["metrics"],peak_cp_error=max(r["metrics"]["cp_error"] for r in rows),
                max_differences=differences, trajectory=[dict(time=r["time"],**{k:r["metrics"][k] for k in keys})
                                                         for r in rows])


def frozen(file):
    row=process_snapshot(file)
    if row["model"]=="s120" or row["model"]=="fermion":
        with np.load(file) as npz:
            state=_restore(npz,"x")
            rhs=matrix_to_mpo(npz["rhs"],state.n)
            exact,_=exact_projected_force(state,rhs)
            runs=[]
            for cap,tol in ((100,1e-7),(240,1e-7),(800,1e-9)):
                vel,meta=projected_force(state,rhs,rtol=tol,maxiter=cap)
                err=float(np.linalg.norm(matrix(vel)-exact))
                runs.append(dict(cap=cap,rtol=tol,error=err,relative=err/max(np.linalg.norm(exact),1e-14),
                                 status=meta["status"],iterations=meta["iterations"]))
            row["same_state_budget_refinement"]=runs
    return row


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["replay","frozen"])
    ap.add_argument("--workers",type=int,default=2)
    args=ap.parse_args()
    names=("swssb_I_endpoint_5.0000000","swssb_I_endpoint_5.2000000","swssb_I_midpoint_5.5000000",
           "s120_II_midpoint_0.0673499","s120_II_endpoint_0.0816151","fermion_I_endpoint_0.0223607")
    items=list(cases()) if args.mode=="replay" else [OLD/"snapshots"/(s+".npz") for s in names]
    with ProcessPoolExecutor(args.workers) as pool, (OUT/(args.mode+".jsonl")).open("w") as out:
        for row in pool.map(replay if args.mode=="replay" else frozen,items):
            out.write(json.dumps(row,allow_nan=False)+"\n")
            out.flush()
