"""Cross-check orbit propagation and large-ring approach to stationarity."""
import json
import numpy as np
from scipy.sparse.linalg import expm_multiply
from .ring_reference import OUT,CORE,model_source
from .ring_runs import generator


def checks():
    for n in (6,8,10,12,14,16,18,20):
        for a in CORE:
            Q,initial,unpack=model_source(n,a,"uniform")
            p0=unpack(initial)
            derivative=generator(n,a)@p0
            first=expm_multiply(.2*Q,initial)
            halves=expm_multiply(.1*Q,expm_multiply(.1*Q,initial))
            rec=dict(n=n,alpha=a,full_vs_orbit_rhs_l1=float(np.linalg.norm(derivative-unpack(Q@initial),1)),
                     split_density_l1=float(np.linalg.norm(first-halves,1)),
                     split_root_fro=float(np.linalg.norm(np.sqrt(np.maximum(unpack(first),0))-
                                                         np.sqrt(np.maximum(unpack(halves),0)))))
            if n<=12:
                independent=expm_multiply(.2*generator(n,a),p0)
                rec["full_vs_orbit_root_fro"]=float(np.linalg.norm(np.sqrt(np.maximum(unpack(first),0))-
                                                                    np.sqrt(np.maximum(independent,0))))
            if n>=14:
                times=(8.,16.,32.,64.,128.,256.)
                traj=[]
                last=0.;state=initial
                for t in times:
                    state=expm_multiply((t-last)*Q,state);traj.append(state);last=t
                rec["late_on_finite_grid"]=[dict(t=t,l1_vs_T256=float(np.linalg.norm(y-traj[-1],1)),
                                                 l1_rhs=float(np.linalg.norm(Q@y,1)))
                                            for t,y in zip(times,traj)]
            yield rec


if __name__=="__main__":
    with (OUT/"reference_checks.jsonl").open("w") as f:
        for r in checks():
            f.write(json.dumps(r,allow_nan=False)+"\n");f.flush()
