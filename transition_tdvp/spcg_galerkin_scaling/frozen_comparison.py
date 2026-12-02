"""Resolved-range, common-input comparison. Frozen measurements never drive evolution."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from factor_tdvp.tangent_solver import matrix,matrix_to_mpo,mpo,tn
from ..adaptive_stabilized.controller import Structure
from ..benchmarks import get_model
from ..davidson import davidson_force
from ..exact_solver_comparison.frozen import _restore
from ..exact_solver_comparison.solvers import exact_ambient_force
from ..method_a import preconditioned_force
from ..swssb_relaxation import UniformOddStart
from .projected_solver import Problem,explicit_system,jacobi_diagonal,_solver

OUT=Path(__file__).with_name("results")
HISTORY=OUT.parents[1]/"exact_solver_comparison"/"results"/"snapshots"
EPS=1e-14
BUDGETS=(4,12,24,48,100,240,800)


def size(a):
    return float(np.linalg.norm(a))


def pair(a,scale):
    n=size(a)
    return dict(absolute=n,relative=n/max(EPS,scale))


def summarize_system(x_mpo,rhs,support,*,compare_legacy=False):
    x=matrix(x_mpo)
    t=perf_counter()
    pa=Problem(x_mpo,matrix_to_mpo(rhs,x_mpo.n),support,1e-12)
    B,K=explicit_system(pa)
    k=K.shape[0]
    vals,U=np.linalg.eigh(K)
    threshold=max(abs(vals))*1e-12
    keep=abs(vals)>threshold
    b=pa.b
    c=U.T@b
    g=U[:,keep]@(c[keep]/vals[keep])
    def decode(v):
        return (B@v).reshape(x.shape)
    def encode(y):
        return (B.conj().T@y.ravel()).real
    f,audit=exact_ambient_force(x,rhs)
    fscale=size(f)
    a=encode(f)
    fa,fg=decode(a),decode(g)
    off=f-fa
    coupling=encode(x@off+off@x)
    e=rhs-x@f-f@x
    projected_e=encode(e)
    def invert(v):
        return U[:,keep]@((U[:,keep].T@v)/vals[keep])
    null_gauge=U[:,~keep]@(U[:,~keep].T@a)
    terms=invert(coupling)+invert(projected_e)-null_gauge
    radial=lambda v: v-x*np.vdot(x,v).real
    eigX=np.linalg.eigvalsh(x)
    positive=eigX[0]>=-1e-12*max(abs(eigX))
    raw_norms=dict(x=size(x),rhs=size(rhs),b=size(b),ambient=fscale,A=size(a),G=size(g))
    row=dict(n=x_mpo.n,support=support,frame_dimension=k,full_frame_dimension=pa.space.frame.dimension,
             ambient_shape=x.shape[0],min_x=float(eigX[0]),positive_metric=bool(positive),norms=raw_norms,
             exact_ambient=audit,projected_cutoff=threshold,projected_condition=float(max(abs(vals))/min(abs(vals[keep]))),
             min_projected_eigenvalue=float(vals[0]),projected_nullity=int(sum(~keep)),null_rhs=size(c[~keep]),
             projection=pair(fg-fa,size(fg)),projection_common_radial=pair(radial(fg)-radial(fa),size(radial(fg))),
             off_tangent=pair(off,fscale),coupling=pair(coupling,size(b)),
             amplified_coupling=pair(invert(coupling),size(g)),
             gauge_term=size(null_gauge),inverse_ambient_defect_term=size(invert(projected_e)),
             block_identity_residual=size((g-a)-terms),full_projected_residual=size(x@fg+fg@x-rhs),
             tangent_projected_residual=size(K@g-b),full_ambient_projected_residual=size(x@fa+fa@x-rhs),
             tangent_ambient_projected_residual=size(K@a-b),frame_setup_s=pa.space.setup_seconds,
             explicit_setup_s=perf_counter()-t)
    ambient_mpo=matrix_to_mpo(f,x_mpo.n)
    original=matrix(tn.tangent_project_two(x_mpo,ambient_mpo))
    native_fa=matrix(pa.space.project(ambient_mpo))
    if support=="odd":
        odd=np.array([bool(bin(i).count("1")%2) for i in range(len(x))])
        original=original*odd[:,None]*odd
    row["legacy_ambient_projection"]=dict(raw=pair(original-native_fa,size(native_fa)),
        common_radial=pair(radial(original-native_fa),size(radial(native_fa))))
    for label,trial in (("A",fa),("G",fg)):
        err=trial-f
        loss=2*np.trace(x@err@err).real
        row[label+"_approximation"]=dict(euclidean=size(err),sylvester_quadratic=float(loss))
    if eigX[0]<-1e-12:
        y,info=davidson_force(x,rhs,rtol=1e-7,maxiter=100)
        provider="Davidson_signed"
    else:
        y,info=preconditioned_force(x_mpo,rhs,rtol=1e-7,maxiter=100)
        y=matrix(y)
        provider="product_PCG"
    approx=decode(encode(y))
    row["ambient_iterative"]=dict(backend=provider,status=info["status"],iterations=info["iterations"],
                                  ambient=pair(y-f,fscale),tangent=pair(approx-fa,size(fa)),
                                  common_radial=pair(radial(approx)-radial(fa),size(radial(fa))),
                                  residual=size(x@y+y@x-rhs))
    setup={}
    t=perf_counter()
    w=np.array([[1.]])
    for local in mpo.product_preconditioner(x_mpo):w=np.kron(w,local)
    tiles=B.T.reshape(k,*x.shape)
    product=(B.conj().T@(w@tiles@w).reshape(k,-1).T).real
    setup["product"]=perf_counter()-t
    t=perf_counter()
    diag=jacobi_diagonal(pa.space,pa.ops)
    inverse=1/np.maximum(abs(diag),max(1e-14,1e-8*np.max(abs(diag))))
    setup["jacobi"]=perf_counter()-t
    jacobi=lambda v:pa.space.restrict(inverse*pa.space.lift(v))
    rows=[]
    for metric in ("lsmr","identity","product","jacobi"):
        pcg=metric!="lsmr" and vals[0]>=-threshold and size(c[~keep])<=max(1e-12,1e-7*size(b))
        # All compared PCG starts share the same Euclidean null gauge.
        if metric!="lsmr" and not np.all(keep):
            projector=U[:,keep]
            restore=lambda z:projector@z
            test=lambda z:projector.T@z
        else:
            restore=test=lambda z:z
        method="pcg" if pcg else "lsmr"
        if not pcg and metric!="lsmr" and np.all(keep):
            rows.append(dict(metric=metric,method="same_lsmr_fallback",reason="signed_or_incompatible"))
            continue
        if not pcg and metric!="lsmr":method="resolved_lsmr_fallback"
        M=lambda z:z
        if metric=="product": M=lambda z:test(product@restore(z))
        if metric=="jacobi": M=lambda z:test(jacobi(restore(z)))
        target=test(b)
        op=lambda z:test(K@restore(z))
        for limit in BUDGETS:
            t=perf_counter()
            z,it,stop=_solver(op,target,M,method,1e-11,1e-14,limit)
            actual=restore(z)
            rows.append(dict(metric=metric,method=method,budget=limit,iterations=it,code=stop,
                curvature_failure=method=="pcg" and stop<0,solve_seconds=perf_counter()-t,
                velocity_error=pair(actual-g,size(g)),null_gauge=size(U[:,~keep].T@actual),
                common_radial_error=pair(radial(decode(actual)-fg),size(radial(fg))),
                true_projected_residual=pair(K@actual-b,size(b)),
                full_residual=size(x@decode(actual)+decode(actual)@x-rhs)))
    row.update(iteration_ladder=rows,metric_setup_s=setup)
    if compare_legacy:
        from ..exact_solver_comparison.solvers import exact_projected_force
        trial,_=exact_projected_force(x_mpo,rhs)
        odd=np.array([bin(i).count("1")%2 for i in range(len(x))],bool)
        masked=trial*odd[:,None]*odd
        row["unrestricted_then_mask"]=dict(before_mask_forbidden=size(trial-masked),
                                             discrepancy=pair(masked-fg,size(fg)))
    return row


def process(path):
    with np.load(path) as s:
        def field(key,default=None):
            return s[key].item() if key in s else default
        model=field("model")
        n=field("n")
        arm=field("arm")
        hist=(path.parent==HISTORY)
        alpha=field("alpha",.44 if model=="swssb" else 0.)
        x=_restore(s,"x")
        a=matrix(x)
        source=s["rhs"] if "rhs" in s else (UniformOddStart(n,alpha) if model=="swssb" else get_model(model,n,None)).rhs(a@a)
        support="odd" if model=="swssb" and not hist else "none"
        result=summarize_system(x,source,support,compare_legacy=(support=="odd" and n<=6))
        result.update(model=model,cap=field("chi",field("cap",x.bond_dimension())),time=field("time"),arm=arm,
                      alpha=alpha,provenance="historical" if hist else "current",file=path.name)
        return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--group",choices=("historical","current","all"),default="all")
    ap.add_argument("--refresh",action="store_true")
    args=ap.parse_args()
    paths=[]
    if args.group!="current": paths+=sorted(HISTORY.glob("*.npz"))
    if args.group!="historical": paths+=sorted((OUT/"frozen_inputs").glob("*.npz"))
    dest=OUT/"force_comparisons.jsonl"
    cached={r["file"]:r for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else {}
    jobs=[p for p in paths if args.refresh or p.name not in cached]
    def flush():
        tmp=dest.with_suffix(".tmp")
        with tmp.open("w") as file:
            for name in sorted(cached):file.write(json.dumps(cached[name],allow_nan=False)+"\n")
        tmp.replace(dest)
    with ProcessPoolExecutor(args.workers) as pool:
        for i,r in enumerate(pool.map(process,jobs),1):
            cached[r["file"]]=r
            if i%10==0:flush()
            print(r["file"],flush=True)
    flush()


if __name__=="__main__":
    main()
