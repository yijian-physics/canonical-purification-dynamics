"""Cross-check diagonal and quantum variation spaces on independently prepared odd-ring roots."""
import json
import numpy as np
from scipy.sparse.linalg import expm_multiply
from factor_tdvp.tangent_solver import tn,matrix
from ..adaptive_stabilized.scan_tdvp import parity_round,parity
from .frozen_comparison import OUT
from .projected_solver import Problem,projected_force
from .ring_runs import generator
from .ring_force import forces


def embed(cores):
    out=tn.MPS(len(cores),max_bond=max(t.shape[-1] for t in cores))
    out.tensors=[np.einsum("asb,si->aib",c,[[1.,0,0,0],[0,0,0,1.]]) for c in cores]
    out.center=len(cores)-1
    return out


def run(n,alpha,cap):
    odd=parity(n).astype(bool)
    M=generator(n,alpha)
    p=expm_multiply(2*M,odd/odd.sum())
    x,cores,_=parity_round(np.sqrt(np.maximum(0.,p)),n,cap)
    rhs=M@(x*x)
    root=embed(cores)
    def op(y):return embed(parity_round(y,n,2**(n//2),normalize=False)[1])
    source=op(rhs)
    problem=Problem(root,source,"odd",1e-12)
    trialA,a=forces(x,cores,rhs,"E-A")
    trialG,g=forces(x,cores,rhs,"E-G",diagnostics=True)
    star=np.zeros_like(x);star[odd]=rhs[odd]/(2*x[odd])
    fg=op(trialG+x*g["radial"])
    v=problem.space.encode(fg)
    resid=np.linalg.norm(problem.apply(v)-problem.b)
    represent=np.linalg.norm(matrix(fg)-matrix(problem.space.decode(v)))
    bound=resid/(2*x[odd].min())
    fA=matrix(problem.space.project(op(star)))
    general,info=projected_force(root,source,support="odd",solver="product",
        positive_lower_bound=x[odd].min(),rtol=1e-11,atol=1e-14,maxiter=300)
    def radial(y):return y-np.diag(x)*np.vdot(np.diag(x),y).real
    return dict(n=n,alpha=alpha,cap=cap,t=2.,preparation="reference compressed only for frozen comparison",
        frame_dimension=problem.space.dimension,diagonal_dimension=g["dimension"],
        projected_full_residual_of_embedded_EII=resid,embedded_EII_tangent_defect=represent,
        certified_coordinate_error_bound=bound,occupied_gap=2*x[odd].min(),
        E_A_difference=np.linalg.norm(radial(fA)-np.diag(trialA)),
        S_II_P_vs_diag_EII=np.linalg.norm(radial(matrix(general))-np.diag(trialG)),
        E_A_vs_diag_EII=np.linalg.norm(trialA-trialG),EII_used_norm=np.linalg.norm(trialG),native=info)


if __name__=="__main__":
    with (OUT/"ring_quantum_cross.jsonl").open("w") as f:
        for n in (6,8):
            for cap in (4,8):
                for a in (.15,.44,.8):
                    r=run(n,a,cap)
                    f.write(json.dumps(r,allow_nan=False)+"\n");f.flush()
                    print(n,cap,a,flush=True)
