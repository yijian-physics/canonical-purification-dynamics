"""Common-gauge frozen test of the projected product metric on a positive range."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import cg

from factor_tdvp.tangent_solver import matrix
from ..method_a import _product_weight
from ..exact_solver_comparison.frozen import _restore
from ..exact_solver_comparison.solvers import make_frame,dense_columns
from .baseline import OLD,OUT


def compare(state,rhs):
    x=matrix(state)
    B=dense_columns(make_frame(state))
    basis=B.T.reshape(-1,len(x),len(x))
    K=(B.conj().T @ (x@basis+basis@x).reshape(len(basis),-1).T).real
    K=(K+K.T)/2
    b=(B.conj().T@rhs.ravel()).real
    eig,U=np.linalg.eigh(K)
    cutoff=1e-12*max(abs(eig))
    W=_product_weight(state)
    W=(W+W.conj().T)/2
    M=(B.conj().T @ (W@basis@W).reshape(len(basis),-1).T).real
    M=(M+M.T)/2
    meta=dict(min_projected_eigenvalue=eig[0],max_projected_eigenvalue=eig[-1],
              min_metric_eigenvalue=np.linalg.eigvalsh(M)[0],cutoff=cutoff,
              discarded_source_norm=np.linalg.norm(U[:,abs(eig)<=cutoff].T@b))
    if eig[0]<-cutoff or meta["discarded_source_norm"]>max(1e-12,1e-9*np.linalg.norm(b)):
        return dict(meta,status="excluded_signed" if eig[0]<-cutoff else "excluded_incompatible")
    keep=eig>cutoff
    P=U[:,keep]
    # A dense resolved-range projector is deliberately used to hold the gauge
    # constant. Both conjugate-gradient trials see the same operator and source.
    op=P.T@K@P
    op=(op+op.T)/2
    reduced=P.T@b
    limit=P@(reduced/eig[keep])
    runs=[]
    for label,m in (("identity",None),("projected_product",P.T@M@P)):
        for rtol in (1e-7,1e-10):
            iterations=[]
            v,info=cg(op,reduced,M=m,rtol=rtol,atol=1e-13,maxiter=800,callback=lambda _:iterations.append(1))
            coord=P@v
            mat=(B@coord).reshape(x.shape)
            runs.append(dict(metric=label,rtol=rtol,iterations=len(iterations),flag=info,
                             original_projected_residual=np.linalg.norm(K@coord-b),
                             original_ambient_residual=np.linalg.norm(x@mat+mat@x-rhs),
                             relative_forward_error=np.linalg.norm(coord-limit)/max(1e-14,np.linalg.norm(limit)),
                             null_gauge=np.linalg.norm(U[:,~keep].T@coord)))
    return dict(meta,status="tested_positive_range",rank=int(sum(keep)),runs=runs)


if __name__=="__main__":
    names=("s120_II_midpoint_0.0673499","s120_II_endpoint_0.0816151",
           "fermion_I_endpoint_0.0223607","fermion_I_seed_0.0010000")
    with (OUT/"projected_product_pcg.jsonl").open("w") as f:
        for name in names:
            with np.load(OLD/"snapshots"/(name+".npz")) as state:
                row=compare(_restore(state,"x"),state["rhs"])
            f.write(json.dumps(dict(snapshot=name,**row),allow_nan=False)+"\n")
