"""Switch off the original pump and open its empty dark orbital on a numerical root."""
import json,gzip
import numpy as np
from factor_tdvp.tangent_solver import tn,mpo,matrix
from cp_accuracy_refinement import hermitian_round
from .coherent_native import OUT,Config
from .coherent_certify import restore,DEST
from .coherent_algebra import dark_creation,dark_projector,multiply,identity,Support,white_test
from .coherent_opening import gaussian_open
from .certificate import CertificateState,native_interval
from ..coherent import make_fermion


def open_dark(x,width,cap,C):
    n=x.n
    d=dark_creation(n)
    adj=mpo.adjoint(d)
    empty=Support(dark_projector(n),True)
    old=empty.projected_exact(x)
    # Already-positive old block, then lift with the one-orbital isometry.
    new=multiply(multiply(d,old),adj)
    p=-np.expm1(-width)
    a=np.sqrt(1-p);b=np.sqrt(p)
    exact=tn.add(old,new,alpha=a,beta=b)
    stored=hermitian_round(exact,cap,normalize=True)
    wrong=hermitian_round(tn.add(old,new,alpha=a,beta=-b),cap,normalize=True)
    leak=tn.distance(x,old)
    truncate=tn.distance(stored,exact)
    direct=(tn.norm(old)+tn.norm(x))*leak+(tn.norm(stored)+tn.norm(exact))*truncate
    # C is the previous numerical whitener, restricted to the old rank.
    c0=empty.projected_exact(C)
    c1=multiply(multiply(d,c0),adj)
    opened_C=tn.add(c0,c1,alpha=1/np.sqrt(a),beta=1/np.sqrt(b))
    _,signed=white_test(stored,opened_C,Support(identity(n),False))
    return stored,wrong,dict(local_density=direct,incoming_leak=leak,compression=truncate,
                            branch=signed,opened_bond=stored.bond_dimension())


def experiment(t=.02,width=.01):
    arms=[]
    for arm in ("S-PCG","S-II-P"):
        cfg=Config(model="fermion",arm=arm)
        with np.load(OUT/(cfg.id+".npz")) as z:
            times=z["t"]
            m=np.flatnonzero(abs(times-t)<1e-12).item()
            x=restore(z,m,cfg.n)
            _,c,s,_=gaussian_open(cfg.n,cfg.seed,cfg.chi,cfg.work)
            for i in range(1,m+1):
                c,pos=white_test(restore(z,i,cfg.n),c,s,max_updates=15)
                if not pos["ok"]:raise ArithmeticError("incoming_sign")
        y,wrong,opening=open_dark(x,width,cfg.chi,c)
        model=make_fermion(cfg.n)
        d=dark_creation(cfg.n);adj=mpo.adjoint(d);P=dark_projector(cfg.n)
        def generator(cores):
            q=tn.MPS(cfg.n);q.tensors=cores
            gain=multiply(multiply(d,q),adj)
            loss=tn.add(multiply(P,q),multiply(q,P),alpha=.5,beta=.5)
            return tn.add(gain,loss,beta=-1.).tensors
        interval=native_interval(x,y,width,model,generator=generator,generator_fro_bound=2.,work=cfg.work)
        with gzip.open(DEST/(cfg.id+".jsonl.gz"),"rt") as f:
            before=next(r for r in map(json.loads,f) if r.get("time")==t)["metrics"]["native"]["cumulative"]
        ledger=CertificateState(time=t,density=before).propose(t+width,min(opening["local_density"],interval["density_bound"]),
                                    root_lower=opening["branch"]["lower"],root_norm_upper=interval["root_norm"])
        # Independent endpoint observer, downstream of the physical switch.
        ref=model.reference_root(t)
        dc=matrix(d)
        p=-np.expm1(-width)
        expected=np.sqrt(1-p)*ref+np.sqrt(p)*dc@ref@dc.conj().T
        a,b=matrix(y),matrix(wrong)
        wrong_sign=np.linalg.eigvalsh(b)
        arms.append(dict(arm=arm,start=t,width=width,previous_bound=before,new_bound=ledger.cp_bound,
                     poly_bound=interval["density_bound"],signed_error=float(np.linalg.norm(a-expected)),
                     negative_branch_error=float(np.linalg.norm(b-expected)),negative_norm=float(np.linalg.norm(wrong_sign[wrong_sign<0])),
                     squared_branch_difference=float(np.linalg.norm(a@a-b@b)),
                     incoming_rank=2**(cfg.n-1),new_rank=2**cfg.n,**opening))
    return arms

if __name__=="__main__":
    (OUT.parent/"coherent_switch.json").write_text(json.dumps(experiment(),indent=2))
