"""Independent, reference-assisted diagnostics at actual numerical roots; never an update."""
import csv
from pathlib import Path
import numpy as np
from .ring_native import OUT,load,fetch,Case
from .ring_observer import vector
from .ring_solver import Frame,force
from ..spcg_galerkin_scaling.ring_force import forces
from ..swssb import swssb_generator


def main():
    rows=[]
    for folder in sorted(OUT.iterdir()):
        if not (folder/"run.jsonl.gz").is_file():continue
        run=load(folder);c=Case(**run[0]["case"])
        if not (c.arm=="G" and c.adaptive=="fixed" and c.metric=="product" and c.mesh=="new" and c.prep=="uniform" and c.guard=="residual" and not c.warm):continue
        if not ((c.n in (6,8) and c.chi in (4,8) and c.T==8. and c.h==.2) or
                (c.n in (8,10) and c.chi in (4,8) and c.T in (1.,2.) and c.h==.1)):continue
        with np.load(folder/"path.npz") as snap:
            for row in run:
                if "checkpoint" not in row or not any(abs(row["t"]-t)<1e-10 for t in (.2,1.,2.,8.)):continue
                x=fetch(snap,row["checkpoint"],c.n);z=vector(x)
                b=swssb_generator(c.n,c.alpha)@(z*z)
                fa,diag=forces(z,x.a,b,"E-A",diagnostics=True)
                fg,_=forces(z,x.a,b,"E-G")
                rowout=dict(n=c.n,alpha=c.alpha,chi=c.chi,t=row["t"],path=folder.name,
                    difference=float(np.linalg.norm(fg-fa)),coupling=diag["coupling"],relative=diag["proj_relative"],
                    lower_K=diag["min_K"],condition_K=diag["max_K"]/diag["min_K"],
                    A_projected=diag["A_projected_residual"],G_full=diag["G_full_residual"])
                for arm,exact in (("A",fa),("G",fg)):
                    for tol in (1e-7,1e-10):
                        approx,info=force(x,c.alpha,arm,32,tol,160)
                        label=f"{arm}_{tol:g}"
                        rowout[label+"_delta"]=np.linalg.norm(vector(approx)-exact)
                        rowout[label+"_bound"]=info["forward_bound"];rowout[label+"_converged"]=info["converged"]
                rows.append(rowout)
    dest=OUT.parent/"ring_frozen.csv"
    with dest.open("w") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


if __name__=="__main__":main()
