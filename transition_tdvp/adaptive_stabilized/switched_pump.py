"""Turn on a previously dark pump mode partway through a three-site trajectory."""
from pathlib import Path
import json
import numpy as np

from factor_tdvp.tangent_solver import matrix,matrix_to_mpo
from ..coherent import _spin_at,_CREATE,make_fermion
from ..evolution import advance_root,initial_pair,Settings,psd_root
from ..rank_opening import opening_probe,confirm_opening,opening_step


class DarkPump:
    """Only the formerly dark creation jump acts after the switch."""
    def __init__(self,n):
        self.n=n
        self.j=sum((-1.)**s*_spin_at(n,s,_CREATE,True).toarray() for s in range(n))/np.sqrt(n)
        self.empty=self.j.conj().T@self.j
        self.filled=np.eye(2**n)-self.empty

    def rhs(self,rho):
        return self.j@rho@self.j.conj().T-(self.empty@rho+rho@self.empty)/2

    def opening_kraus(self,h):
        return (self.filled+np.exp(-h/2)*self.empty, np.sqrt(-np.expm1(-h))*self.j)


def measure():
    old=make_fermion(3)
    cfg=Settings("A",4)
    x,h=initial_pair(old,cfg)
    switch=.04
    for dt in np.diff(np.r_[0.,np.geomspace(.001,switch,17)]):
        x,h,_=advance_root(old,x,h,dt,cfg)
    new=DarkPump(old.n)
    # Enforce the old model's occupied support until the switch. Floating point
    # occupation of the dark orbital must not turn a physical opening into a full-rank input.
    in_raw=matrix(x)
    a=new.empty@in_raw@new.empty
    a/=np.linalg.norm(a)
    x=matrix_to_mpo(a,3,4)
    dt=.008
    p=opening_probe(new,x,dt=dt)
    check=confirm_opening(new,x,dt)
    prior=confirm_opening(old,x,dt)
    y,_,audit=opening_step(new,x,h,dt,4,probe=p)
    rho_num=sum(k@(a@a)@k.conj().T for k in new.opening_kraus(dt))
    # Score from an independently propagated analytic Gaussian state before the switch.
    exact=old.reference(switch)
    rho_final=sum(k@exact@k.conj().T for k in new.opening_kraus(dt))
    final=matrix(y)
    return dict(n=3,switch_time=switch,duration=dt,removed_before_switch=float(np.linalg.norm(a-in_raw)),
                incoming_cp_error=float(np.linalg.norm(a-old.reference_root(switch))),
                old_generator_confirmation=prior,new_generator_probe=p,new_generator_confirmation=check,
                audit=audit,final_cp_error=float(np.linalg.norm(final-psd_root(rho_final))),
                density_difference_from_incoming_channel=float(np.linalg.norm(final@final-rho_num)),
                final_dark_occupation=float(np.trace(new.filled@final@final).real),
                expected_dark_occupation=float(-np.expm1(-dt)))


if __name__=="__main__":
    path=Path(__file__).with_name("results")/"switched_pump.json"
    path.write_text(json.dumps(measure(),indent=2,allow_nan=False)+"\n")
