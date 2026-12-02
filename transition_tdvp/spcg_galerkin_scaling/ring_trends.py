"""Finite-window shape and descriptive rank associations, without thermodynamic extrapolation."""
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit,OptimizeWarning
from scipy.stats import spearmanr
from .ring_reference import OUT,CORE
from .ring_analysis import read,necessary


def fit(model,x,y):
    if model=="constant":return lambda xx:np.full_like(xx,float(np.mean(y)),dtype=float)
    if model in ("log","power","exponential"):
        logx=model!="exponential"
        X=np.log(x) if logx else x
        Y=np.log(y) if model!="log" else y
        m,b=np.polyfit(X,Y,1)
        return lambda xx:(np.exp(m*(np.log(xx) if logx else xx)+b) if model!="log" else m*np.log(xx)+b)
    def fn(v,a,b,k):return a+b*np.exp(-v/k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        b,_=curve_fit(fn,x,y,p0=[y[-1],y[0]-y[-1],5],bounds=([-np.inf,-np.inf,.5],[np.inf,np.inf,100]),maxfev=10000)
    return lambda xx:fn(xx,*b)


def fit_rows(ref):
    rows=[]
    for a in CORE:
        for t in (2.,8.,128.):
            for nmin in (6,10,12):
                ns=np.array(sorted(n for n,aa,tt in ref if aa==a and tt==t and n>=nmin))
                measures=dict(entropy=[ref[n,a,t]["schmidt"][n//2-1]["S1"] for n in ns],
                              necessary_1e3=[necessary(ref[n,a,t],.001) for n in ns])
                for measure,ys in measures.items():
                    y=np.array(ys)
                    for model in (("constant","log","saturating") if measure=="entropy" else ("constant","power","exponential")):
                        fn=fit(model,ns,y);err=[]
                        for k,_ in enumerate(y):
                            train=np.arange(len(y))!=k
                            cv=fit(model,ns[train],y[train]);err.append(float(cv(ns[k])-y[k]))
                        rows.append(dict(alpha=a,t=t,n_min=nmin,n_max=int(ns[-1]),sizes=ns.tolist(),quantity=measure,model=model,
                                         rmse=float(np.linalg.norm(fn(ns)-y)/np.sqrt(len(y))),leave_one_size_out_rmse=float(np.linalg.norm(err)/np.sqrt(len(y)))))
    return rows


def association(ref,fr):
    rows=[]
    for n in (8,10,12,14):
        for m in ("A-PCG","G-P"):
            for t in (.2,2.,8.):
                q=fr[(fr.n==n)&(fr.t==t)&(fr.method==m)&(fr.chi==4)].sort_values("stop").drop_duplicates("alpha",keep="last")
                if len(q)<3:continue
                variables={k:q[k].tolist() for k in ("proj_relative","coupling_relative","condition_upper")}
                r=[ref[n,a,t] for a in q.alpha]
                variables.update(floor=[v["bonds"]["4"]["floor"] for v in r],central_entropy=[v["schmidt"][n//2-1]["S1"] for v in r],
                                 local_cmi_w1=[v["local"]["1"]["cmi"] for v in r],full_cmi_w1=[v["full_exterior_cmi"]["1"] for v in r])
                for k,v in variables.items():
                    if k=="proj_relative":continue
                    coeff=float(spearmanr(variables["proj_relative"],v).statistic)
                    if not np.isfinite(coeff):continue
                    rows.append(dict(n=n,chi=4,t=t,arm=m,n_rates=len(q),rates=q.alpha.tolist(),x="proj_relative",y=k,spearman=coeff))
    return rows


if __name__=="__main__":
    refs={(r["n"],r["alpha"],r["t"]):r for p in (OUT/"references").glob("uniform-*.gz") for r in read(p)}
    fr=pd.DataFrame(read(OUT/"frozen.jsonl.gz"))
    for name,rows in (("finite_size_shape",fit_rows(refs)),("associations",association(refs,fr))):
        with (OUT/(name+".jsonl")).open("w") as f:
            for r in rows:f.write(json.dumps(r,allow_nan=False)+"\n")
