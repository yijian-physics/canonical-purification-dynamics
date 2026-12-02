"""Independent physical propagator for A+ and reference checks from the common input."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from ..coherent import CoherentChain, make_fermion, make_s120
from ..auxiliary_spin import AuxiliarySpin, make_auxiliary_spin
from ..swssb import SWSSBModel, make_swssb
from ..swssb_relaxation import UniformOddStart
from .diagnostics import Scorer, odd_mask


class IndependentDensity:
    """Propagate the input with a classical finite matrix or a sparse Lindbladian.

    Each query evolves directly from the common initial density, mathematically
    the same independent physical trajectory on any increasing mesh. Returns
    a Hermitian density, with no positivity clipping or trace renormalization.
    """
    def __init__(self,model):
        self.model=model
        self.initial=model.initial_density
        self.d=self.initial.shape[0]
        self._cache={}
        if isinstance(model,SWSSBModel):
            odd=odd_mask(model.n)
            self._occupations=np.diag(self.initial)[odd]
            if np.linalg.norm(np.diag(np.diag(self.initial))-self.initial)>1.e-14 or np.any(np.diag(self.initial)[~odd]):
                raise ValueError("odd classical density required for SWSSB independent propagator")
            self.odd=odd
            self.generator=model.generator[odd,:][:,odd].toarray()
            self.kind="odd_population_dense_expm"
        elif isinstance(model,(CoherentChain,AuxiliarySpin)):
            jumps=model.jumps if isinstance(model,AuxiliarySpin) else model._jumps
            identity=sparse.eye(self.d,format="csr")
            self.generator=sparse.csr_matrix((self.d**2,self.d**2),dtype=float)
            for j,k in jumps:
                # Row-major vec(A rho B) = (A ⊗ Bᵀ) vec(rho).
                self.generator+=sparse.kron(j,j.conjugate(),format="csr")-.5*(
                    sparse.kron(k,identity,format="csr")+sparse.kron(identity,k.T,format="csr"))
            self.kind="sparse_lindblad_expm_multiply"
        else:
            raise ValueError("no independent propagator registered for this generator")

    def at(self,t):
        t=float(t)
        if not np.isfinite(t) or t<0:
            raise ValueError("finite nonnegative time required")
        if t not in self._cache:
            if t==0.:
                rho=self.initial.copy()
            elif self.kind=="odd_population_dense_expm":
                p=np.zeros(self.d)
                p[self.odd]=expm(t*self.generator)@self._occupations
                rho=np.diag(p)
            else:
                rho=expm_multiply(t*self.generator,self.initial.ravel()).reshape(self.initial.shape)
                rho=(rho+rho.conj().T)/2
            self._cache[t]=rho
        return self._cache[t]


def verify(model, name, times):
    independent=IndependentDensity(model)
    scorer=Scorer(model,16)
    for t in times:
        rho,root=scorer.reference(t)
        secondary=independent.at(t)
        # Separate adaptive integrations of the physical equation, in population
        # space for SWSSB and the full density matrix for the coherent chains.
        if isinstance(model,SWSSBModel):
            def rhs(_,a):return model.generator@a
            y0=model.initial
        else:
            def rhs(_,a):return model.rhs(a.reshape(rho.shape)).ravel()
            y0=model.initial_density.ravel()
        approximations=[];evaluations=[]
        for tolerance in (1e-8,1e-12):
            out=solve_ivp(rhs,(0.,t),y0,method="DOP853",rtol=tolerance,atol=tolerance*.01,t_eval=[t])
            if not out.success:
                raise ArithmeticError(out.message)
            y=out.y[:,-1]
            approximations.append(np.diag(y) if isinstance(model,SWSSBModel) else y.reshape(rho.shape))
            evaluations.append(out.nfev)
        # A generic test operator catches transposition convention mistakes in
        # superoperator assembly that a symmetric physical trajectory can hide.
        rng=np.random.default_rng(455)
        if isinstance(model,SWSSBModel):
            v=rng.normal(size=independent.d)
            v[~independent.odd]=0.
            rhs_diff=model.rhs(np.diag(v))[np.ix_(independent.odd,independent.odd)]-np.diag(independent.generator@v[independent.odd])
        else:
            v=rng.normal(size=rho.shape)+1j*rng.normal(size=rho.shape)
            v=(v+v.conj().T)/2
            rhs_diff=model.rhs(v)-(independent.generator@v.ravel()).reshape(rho.shape)
        values,u=np.linalg.eigh(secondary)
        floor=4*np.finfo(float).eps*max(abs(values))
        root_check=(u*np.sqrt(np.where(values>floor,values,0.)))@u.conj().T
        root_uncut=(u*np.sqrt(np.maximum(values,0.)))@u.conj().T
        row=dict(model=name,n=model.n,time=t,physical_propagator=independent.kind,
                 independent_root_difference=float(np.linalg.norm(root-root_check)),
                 independent_root_cutoff=float(floor),
                 uncut_independent_root_difference=float(np.linalg.norm(root-root_uncut)),
                 density_fro_difference=float(np.linalg.norm(rho-secondary)),
                 density_trace_norm_difference=float(np.sum(abs(np.linalg.eigvalsh(rho-secondary)))),
                 reference_min_density=float(np.linalg.eigvalsh(rho)[0]),aux_min_density=float(np.linalg.eigvalsh(secondary)[0]),
                 reference_trace_drift=float(np.trace(rho).real-1),aux_trace_drift=float(np.trace(secondary).real-1),
                 initial_error=float(np.linalg.norm(independent.at(0.)-model.reference(0.))),
                 root_square_error=float(np.linalg.norm(root@root-rho)),evals=evaluations,
                 rk_loose_error=float(np.linalg.norm(approximations[0]-rho)),
                 rk_tight_error=float(np.linalg.norm(approximations[1]-rho)),
                 rk_refinement_change=float(np.linalg.norm(approximations[0]-approximations[1])),
                 rhs_convention_difference=float(np.linalg.norm(rhs_diff)))
        if isinstance(model,SWSSBModel):
            row.update(even_weight=float(np.diag(secondary)[~independent.odd].sum()))
        if name=="fermion":
            row.update(dark_weight=float(np.trace(scorer.dark_number@secondary).real))
        yield row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results"/"reference_checks.jsonl")
    opts=parser.parse_args()
    cases=[(UniformOddStart(6,.44),"swssb_uniform",(.2,4.,8.)),(make_swssb(8,.44),"swssb_local",(.5,)),
           (make_fermion(4),"fermion",(.001,.08,.5)),(make_s120(4),"s120",(.001,.08,.5)),
           (make_auxiliary_spin(6),"native_spin",(.04,))]
    opts.out.parent.mkdir(parents=True,exist_ok=True)
    with opts.out.open("w") as f:
        for model,name,times in cases:
            for row in verify(model,name,times):
                f.write(json.dumps(row,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
