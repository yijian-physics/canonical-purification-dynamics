"""Independent coherent-chain observers, in the paired computational-site convention."""
from itertools import product
from pathlib import Path
import gzip
import json
import numpy as np
from scipy.special import entr
from factor_tdvp.tangent_solver import tn, matrix
from ..coherent import make_fermion,make_s120,spin_interval_xbasis
from ..evolution import psd_root


def _modes(n,t):
    incidence=np.eye(n)[:-1]+np.eye(n,k=1)[:-1]
    rates,u=np.linalg.eigh(incidence.T@incidence)
    rates[0]=0.
    return -np.expm1(-t*rates),np.exp(-t*rates),u


def gaussian_root_mpo(n,t,chi):
    """Conjugate the Gaussian mode root by actual adjacent Fock-space rotations.

    Sum of discarded Frobenius norms bounds the approximation error in exact
    arithmetic because the two-site superoperators are unitary and the incoming
    block has orthonormal outer environments. No normalization is applied.
    """
    if n<1 or t<0 or chi<1:
        raise ValueError("positive mode count/cap and nonnegative time required")
    occ,empty,u=_modes(n,t)
    state=tn.MPS(n,max_bond=chi)
    state.tensors=[np.array([np.sqrt(e),0.,0.,np.sqrt(p)]).reshape(1,4,1) for e,p in zip(empty,occ)]
    rotations=[]
    for col in range(n-1):
        for i in range(n-1,col,-1):
            a,b=u[i-1,col],u[i,col]
            r=np.hypot(a,b)
            if r==0:continue
            c,s=a/r,b/r
            g=np.array([[c,s],[-s,c]])
            u[i-1:i+1]=g@u[i-1:i+1]
            rotations.append((i-1,g.T))
    for site,g in reversed(rotations):
        gate=np.eye(4)
        gate[np.ix_([2,1],[2,1])]=g
        # Reorder |out1,out2><in1,in2| on each side of the superoperator.
        paired=np.kron(gate,gate).reshape([2]*8).transpose(0,2,1,3,4,6,5,7).reshape(16,16)
        state.apply_gate(site,2,paired)
    return state,float(np.sqrt(state.discarded_weights).sum())


def gaussian_root_error(candidate,n,t,chi):
    """Stable norm of the MPO difference and a truncation-bracketed error interval."""
    ref,tail=gaussian_root_mpo(n,t,chi)
    diff=tn.add(candidate,ref,beta=-1.)
    # Canonical QR computes a squared difference without subtracting two unit overlaps.
    diff.center=n-1
    diff.move_center(0)
    observed=float(np.linalg.norm(diff.tensors[0]))
    return dict(difference=observed,lower=max(0.,observed-tail),upper=observed+tail,
                reference_discard_sum=tail,reference_bond=ref.bond_dimension())


def spin_density_mpo(n,t):
    """Equation S125 as an exact bond-three transfer matrix, rotated from the X basis."""
    if n<1 or t<0:raise ValueError("positive length and nonnegative time required")
    d=np.array([0.,2.,-2.,0.])
    charges=np.array([0.,2.,-2.])
    keys=[0,1,2,0]
    had=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    rotation=np.kron(had,had)
    out=tn.MPS(n,max_bond=3)
    cores=[]
    for i in range(n):
        core=np.zeros((1 if i==0 else 3,4,1 if i==n-1 else 3))
        for a in range(core.shape[0]):
            cost=d**2 if i==0 else (charges[a]+d)**2
            if i==n-1:cost=cost+d**2
            core[a,np.arange(4),[0]*4 if i==n-1 else keys]=.5*np.exp(-.5*t*cost)
        cores.append(np.einsum("uv,avb->aub",rotation,core))
    out.tensors=cores
    return out


def _binary_spectrum(prob,q,limit):
    """Largest probabilities and discarded probability using positive sums only."""
    retained=np.ones(1)
    lost=0.
    for a,b in zip(prob,q):
        all_values=np.sort(np.r_[a*retained,b*retained])[::-1]
        lost+=all_values[limit:].sum()
        retained=all_values[:limit]
    return retained,lost


def gaussian_spectra(n,t,cap=256):
    p,q,u=_modes(n,t)
    occupied=np.vstack([u*np.sqrt(p),u*np.sqrt(q)])
    unoccupied=np.vstack([u*np.sqrt(q),-u*np.sqrt(p)])
    cuts=[]
    for cut in range(1,n):
        sites=np.arange(cut) if cut<=n-cut else np.arange(cut,n)
        rows=np.r_[sites,n+sites]
        a=np.linalg.svd(occupied[rows],compute_uv=False)**2
        b=(np.linalg.svd(unoccupied[rows],compute_uv=False)**2)[::-1]
        pair_sum=a+b
        a,b=a/pair_sum,b/pair_sum
        kept,lost=_binary_spectrum(a,b,cap)
        cuts.append(dict(cut=cut,top_schmidt=np.sqrt(kept).tolist(),discarded_mass=float(lost),
                         entropy=float(np.sum(entr(a)+entr(b))),renyi2=float(-np.log(a*a+b*b).sum())))
    return cuts


def gaussian_cmi(n,t):
    p,_,u=_modes(n,t)
    cov=(u*p)@u.T
    def entropy(first,length):
        e=np.clip(np.linalg.eigvalsh(cov[first:first+length,first:first+length]),0.,1.)
        return np.sum(entr(e)+entr(1-e))
    out={}
    for width in range(1,n-1):
        i=(n-width-2)//2
        out[width]=float(entropy(i,width+1)+entropy(i+1,width+1)-entropy(i+1,width)-entropy(i,width+2))
    return out


def reference_study():
    base=Path(__file__).with_name("results")
    with gzip.open(base/"coherent_reference.jsonl.gz","wt") as dest:
        for n,t in product((4,6,8,12,16,24,32),(.001,.01,.04,.1,.25,.5,1.,2.)):
            cuts=gaussian_spectra(n,t)
            row=dict(model="fermion",n=n,time=t,cuts=cuts,cmi=gaussian_cmi(n,t),
                     reference="purified Slater cut with complementary spectra")
            if n in (4,6,8) and t in (.04,.5,2.):
                exact=make_fermion(n).reference_root(t)
                paired=tn.to_interleaved(exact,n)
                row["maximum_cut_spectrum_error"]=max(
                    np.linalg.norm(np.linalg.svd(paired.reshape(4**c["cut"],-1),compute_uv=False)
                                   -np.array(c["top_schmidt"])) for c in cuts)
                ref,bound=gaussian_root_mpo(n,t,32)
                row.update(circuit_bond=32,circuit_root_error=float(np.linalg.norm(matrix(ref)-exact)),
                           circuit_discard_bound=bound)
            dest.write(json.dumps(row,allow_nan=False)+"\n")
        for n,t in product((4,6,8,10),(.04,.5,2.)):
            rho=matrix(spin_density_mpo(n,t))
            wat=psd_root(rho)
            pair=tn.to_interleaved(wat,n)
            cuts=[]
            for cut in range(1,n):
                s=np.linalg.svd(pair.reshape(4**cut,-1),compute_uv=False)
                cuts.append(dict(cut=cut,top_schmidt=s[:256].tolist(),discarded_mass=float(s[256:]@s[256:]),
                                 entropy=float(entr(s*s).sum()),renyi2=float(-np.log((s**4).sum()))))
            check=np.linalg.norm(rho-make_s120(n).reference(t)) if n<=8 else None
            row=dict(model="s120",n=n,time=t,cuts=cuts,cmi=make_s120(n).observables(rho)["cmi"],
                     reference="S125 transfer MPO and dense positive root",min_density=np.linalg.eigvalsh(rho)[0],
                     square_residual=float(np.linalg.norm(wat@wat-rho)),comparison=check)
            dest.write(json.dumps(row,allow_nan=False)+"\n")


if __name__=="__main__":
    reference_study()
