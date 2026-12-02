"""Time native tensor contractions on a prespecified subset of accepted checkpoints."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from factor_tdvp.tangent_solver import matrix,matrix_to_mpo
from ..benchmarks import get_model
from ..swssb_relaxation import UniformOddStart
from ..exact_solver_comparison.frozen import _restore
from .frozen_comparison import OUT
from .projected_solver import projected_force


# The physical eigensolve certifies the input and the exact force scores the
# output offline. Both are validation-only and are excluded from native timing.
CASES=(("s120",4,16,.04),("fermion",4,2,.04),("fermion",5,4,.25),
       ("s120",5,4,.25),("swssb",6,4,2.))


def main():
    out=OUT/"native_frozen_costs.jsonl"
    with out.open("w") as f:
        for model,n,chi,time in CASES:
            pattern=f"{model}_{n}_{chi}_S-II-P_*_0.44_fixed_0.0001_0.001_1e-07_0_davidson_0_0.2_False_{time}.npz"
            paths=list((OUT/"frozen_inputs").glob(pattern))
            if not paths:
                print("missing",pattern,flush=True)
                continue
            path=paths[0]
            with np.load(path) as s:x=_restore(s,"x")
            support="odd" if model=="swssb" else "none"
            xx=matrix(x)
            rr=(UniformOddStart(n,.44) if model=="swssb" else get_model(model,n,None)).rhs(xx@xx)
            rhs=matrix_to_mpo(rr,n)
            occupied=np.array([bool(bin(i).count("1")%2) if support=="odd" else True for i in range(2**n)])
            lower=np.linalg.eigvalsh(xx[occupied,:][:,occupied])[0]
            exact,_=projected_force(x,rhs,support=support,solver="exact")
            fg=matrix(exact)
            radial=lambda v:v-xx*np.vdot(v,xx).real
            norm=np.linalg.norm(radial(fg))
            for solver in ("lsmr","identity","product","jacobi"):
                prior=None
                for tol in (1e-7,1e-10):
                    start=perf_counter()
                    result,info=projected_force(x,rhs,support=support,solver=solver,
                        positive_lower_bound=max(0.,float(lower)-1e-13),maxiter=160,rtol=tol,atol=1e-13)
                    elapsed=perf_counter()-start
                    current=matrix(result)
                    info.update(file=path.name,n=n,cap=chi,time=time,model=model,support=support,metric=solver,
                        tolerance=tol,occupied_min_eigenvalue=lower,wall_seconds=elapsed,
                        relative_used_velocity_error=np.linalg.norm(radial(current-fg))/max(1e-14,norm),
                        relative_velocity_change_from_looser=None if prior is None else
                            np.linalg.norm(radial(current-prior))/max(1e-14,norm))
                    f.write(json.dumps(info,allow_nan=False)+"\n")
                    f.flush()
                    prior=current
                print(model,n,solver,flush=True)


if __name__=="__main__":main()
