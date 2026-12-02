"""Polynomial-size physical spin marginals and refined signed Gaussian MPO reference."""
import argparse
import json
from time import perf_counter
import numpy as np
from scipy.special import entr
from factor_tdvp.tangent_solver import tn,matrix
from ..coherent import spin_interval_xbasis,initial_cmi_slope
from .coherent_reference import spin_density_mpo,gaussian_root_mpo,gaussian_root_error
from .general import OUT


def marginal(state,lo,length):
    left=np.ones(1);right=np.ones(1)
    for core in state.tensors[:lo]:left=left@(core[:,0,:]+core[:,3,:])
    for core in reversed(state.tensors[lo+length:]):right=(core[:,0,:]+core[:,3,:])@right
    part=tn.MPS(length)
    part.tensors=[v.copy() for v in state.tensors[lo:lo+length]]
    part.tensors[0]=np.einsum("a,asb->sb",left,part.tensors[0])[None,:,:]
    part.tensors[-1]=np.einsum("asb,b->as",part.tensors[-1],right)[:,:,None]
    return matrix(part)


def spin():
    with open(OUT/"spin_large_marginals.jsonl","w") as output:
        for n in (12,16,24,32):
            for t in (1e-5,.001,.04,.5,2.):
                started=perf_counter()
                state=spin_density_mpo(n,t)
                entropy={};resid={};trace={}
                for width in range(1,10):
                    rho=marginal(state,(n-width)//2,width)
                    spectrum=np.linalg.eigvalsh((rho+rho.conj().T)/2)
                    independent=np.linalg.eigvalsh(spin_interval_xbasis(width,t))
                    entropy[width]=float(entr(spectrum.clip(0)).sum())
                    resid[width]=float(np.linalg.norm(spectrum-independent))
                    trace[width]=abs(float(np.trace(rho).real)-1)
                cmi={w:2*entropy[w+1]-entropy[w]-entropy[w+2] for w in range(1,8)}
                output.write(json.dumps(dict(n=n,t=t,cmi=cmi,initial_slope={w:initial_cmi_slope(w) for w in cmi},
                    maximum_local_spectrum_discrepancy=max(resid.values()),maximum_local_trace_defect=max(trace.values()),
                    largest_marginal_sites=9,physical_density_bond=state.bond_dimension(),seconds=perf_counter()-started))+"\n")


def gaussian():
    with open(OUT/"gaussian_refinement.jsonl","w") as output:
        for n in (12,16,24,32):
            t=.5
            x,_=gaussian_root_mpo(n,t,8)
            for cap in (64,96):
                start=perf_counter()
                record=gaussian_root_error(x,n,t,cap)
                output.write(json.dumps(dict(n=n,time=t,candidate_cap=8,reference_cap=cap,seconds=perf_counter()-start,**record))+"\n")
                output.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("observer",choices=("spin","gaussian"))
    (spin if p.parse_args().observer=="spin" else gaussian)()
