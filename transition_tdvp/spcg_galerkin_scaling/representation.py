"""Independent finite-bond compression comparisons on coherent reference roots."""
from itertools import product
import json
import numpy as np
from factor_tdvp.tangent_solver import matrix, matrix_to_mpo,tn
from ..adaptive_stabilized.controller import Structure
from ..coherent import make_fermion
from ..evolution import psd_root
from .coherent_reference import spin_density_mpo
from .general import OUT


def run():
    with (OUT/"coherent_representation.jsonl").open("w") as out:
        for model,n,t in product(("fermion","s120"),(4,5,6,8),(.04,.25,.5,2.)):
            if model=="fermion":
                ref=make_fermion(n).reference_root(t)
                P=Structure(n,"dark").projector
            else:ref=psd_root(matrix(spin_density_mpo(n,t)))
            paired=tn.to_interleaved(ref,n)
            spectra=[np.linalg.svd(paired.reshape(4**j,-1),compute_uv=False) for j in range(1,n)]
            for cap in (2,4,8,12,16,24,32):
                approx=matrix(matrix_to_mpo(ref,n,cap))
                approx/=np.linalg.norm(approx)
                floor=max(np.linalg.norm(s[cap:]) for s in spectra)
                row=dict(model=model,n=n,time=t,cap=cap,floor=floor,normalized_ttsvd=np.linalg.norm(approx-ref))
                if model=="fermion":
                    proj=P@approx@P
                    proj/=np.linalg.norm(proj)
                    row.update(ordinary_leakage=np.linalg.norm((np.eye(2**n)-P)@approx),
                               projected_error=np.linalg.norm(proj-ref),projected_leakage=np.linalg.norm((np.eye(2**n)-P)@proj))
                    # Exact projected matrix prior to numerical rank classification.
                    cp=tn.to_interleaved(proj,n)
                    sp=[np.linalg.svd(cp.reshape(4**j,-1),compute_uv=False) for j in range(1,n)]
                    rank=max(int(sum(s>1e-12)) for s in sp)
                    after=matrix(matrix_to_mpo(proj,n,rank))
                    row.update(projected_realized_bond=rank,reconstruction_difference=np.linalg.norm(after-proj),
                               reconstructed_leakage=np.linalg.norm(after-P@after@P))
                out.write(json.dumps(row,allow_nan=False)+"\n")


if __name__=="__main__":run()
