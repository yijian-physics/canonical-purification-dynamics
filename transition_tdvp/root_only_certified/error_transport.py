"""Independent reference-assisted error transport on selected native ring paths."""
import csv
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import expm_multiply
from .ring_native import OUT,Case,load,fetch
from .ring_observer import vector
from ..swssb import swssb_generator


def audit(folder):
    journal=load(folder);c=Case(**journal[0]["case"]);n=c.n
    if not (c.n in (6,8,10,12) and c.prep=="uniform" and c.T==8. and c.alpha in (.15,.44,.8)
            and c.adaptive=="fixed" and c.metric=="product" and c.h in (.1,.2)
            and c.mesh!="legacy" and (n!=12 or c.work>=64)):return []
    odd=np.array([i for i in range(2**n) if bin(i).count("1")%2],dtype=int)
    G=swssb_generator(n,c.alpha)[odd][:,odd];p=np.full(len(odd),1/len(odd))
    rows=[]
    with np.load(folder/"path.npz") as data:
        for r in (r for r in journal if "checkpoint" in r):
            x=vector(fetch(data,r["checkpoint"],n))[odd]
            if r["t"]>0:
                h=r["t"]-prev_t
                prop=expm_multiply(h*G,np.column_stack((prev*prev,p)))
                u,v=np.sqrt(np.maximum(0,prop[:,0])),np.sqrt(np.maximum(0,prop[:,1]))
                local=x-u;carried=u-v;combined=x-v
                loc=float(np.linalg.norm(local));old=float(np.linalg.norm(carried))
                cos=float(local@carried/max(1e-30,loc*old))
                rows.append(dict(case=c.name,n=n,rate=c.alpha,arm=c.arm,chi=c.chi,t=r["t"],h=h,
                    local_signed=loc,transported=old,actual=float(np.linalg.norm(combined)),cosine=cos,
                    previous_signed=float(np.linalg.norm(prev-np.sqrt(np.maximum(0,p)))),
                    norm_identity=abs(float(combined@combined-local@local-carried@carried-2*(local@carried)))))
                p=prop[:,1]
            prev_t=r["t"];prev=x
    return rows


def main():
    rows=[]
    for folder in sorted(OUT.iterdir()):
        if (folder/"run.jsonl.gz").exists():rows.extend(audit(folder))
    with (OUT.parent/"error_transport.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),"reference-assisted local comparisons")


if __name__=="__main__":main()
