"""Common-input stress tests on the historical stored midpoints and endpoints."""
import json
import gzip
from pathlib import Path
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized.controller import Structure,psd_root,negativity,trace_norm
from ..adaptive_stabilized.witness import fit_guard
from ..benchmarks import get_model
from ..exact_solver_comparison.diagnostics import Scorer
from ..spcg_galerkin_scaling.frozen_comparison import process,HISTORY
from .policies import density_factor

OUT=Path(__file__).with_name("results")
FILES=("s120_II_midpoint_0.0673499.npz","s120_II_midpoint_0.0766594.npz","swssb_I_midpoint_5.1000000.npz")


def repair(snapshot):
    with np.load(snapshot) as a:
        raw=a["x"];old=a["h"];t=a["time"].item()
    model=get_model("s120",4,None);_,target=Scorer(model,16).reference(t)
    clean=np.diag([-.6,.8]+[0.]*14).astype(raw.dtype)
    rows=[]
    for label,x,h,ref in (("historical",raw,old,target),("signed_exact_density",clean,psd_root(np.abs(clean)),abs(clean))):
        for cap in (2,8,16):
            st=Structure(4,"none")
            store=lambda v,k:matrix(st.store(v,k))
            candidates={"unchanged":(x,None)}
            for style in ("abs","polar","positive_part"):
                y,info=st.retract(x,cap,style)
                candidates[style]=(matrix(y),None)
            for mode in ("active","passive"):
                y,f,info=fit_guard(x,h,cap,cap,tol=.0001,mode=mode,retract=store)
                candidates[mode]=(y,dict(accepted=info["repair_accepted"],retry=info["needs_retry"]))
            for name,seed in (("incoming",h),("zero",np.zeros_like(h))):
                f,history=density_factor(x,seed,cap,st)
                candidates["density_fit_"+name]=(matrix(st.store(f@f,cap,True)),dict(history=history))
            for name,(y,info) in candidates.items():
                rows.append(dict(snapshot=snapshot.name,case=label,chi=cap,method=name,negative=negativity(y),
                    signed=float(np.linalg.norm(y-ref)),physical_shift=trace_norm(y@y-x@x),details=info))
    return rows


def main():
    out=[process(HISTORY/p) for p in FILES]
    with gzip.open(OUT/"frozen_stress.json.gz","wt") as f: json.dump(out,f,allow_nan=False)
    rows=repair(HISTORY/"s120_II_endpoint_0.0816151.npz")
    (OUT/"repair_stress.json").write_text(json.dumps(rows,allow_nan=False)+"\n")


if __name__=="__main__":main()
