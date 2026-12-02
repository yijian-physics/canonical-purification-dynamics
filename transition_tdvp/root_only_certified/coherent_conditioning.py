"""Post-hoc conditioning work on actual checkpoints, never independent density propagation."""
import csv,gzip,json
from time import perf_counter
import numpy as np
from .coherent_native import OUT,Config
from .coherent_certify import restore
from .coherent_opening import prepare,audit_stored
from .coherent_algebra import white_test
from ..coherent import make_s120,make_fermion

def main():
    rows=[]
    for path in sorted(OUT.glob("*.jsonl.gz")):
        with gzip.open(path,"rt") as f:m,*records=map(json.loads,f)
        c=Config(**m["config"])
        if not (c.chi==16 and c.metric=="product" and c.preparation=="native" and c.seed==.001 and
             ((c.n==4 and c.stop==2 and c.ratio==.33) or (c.n==5 and c.maxiter==256 and c.stop==.02))):continue
        clock=perf_counter()
        model=(make_fermion if c.model=="fermion" else make_s120)(c.n)
        _,C,support,_=prepare(model,c.seed,c.chi,c.work)
        good=True;peak=0;iters=0;resets=0;min_gap=1.;max_eta=0
        with np.load(OUT/path.name.replace(".jsonl.gz",".npz")) as z:
            for i in range(1,len(z["t"])):
                x=restore(z,i,c.n)
                C,sign=audit_stored(x,C,support,c.work)
                resets+=int(sign.get("fresh_from_stored_root",False))
                if not sign["ok"]:good=False;break
                peak=max(peak,C.bond_dimension());iters+=sign["updates"]
                min_gap=min(min_gap,sign["lower"]);max_eta=max(max_eta,sign["eta"])
        actual=sum(s.get("sign",{}).get("updates",0) for r in records for s in r.get("stages",[]))
        tests=sum("sign" in s for r in records for s in r.get("stages",[]))
        rows.append(dict(model=c.model,n=c.n,arm=c.arm,stop=c.stop,cap=c.chi,verified=good,retained_H_bond=0,
                      endpoint_audit_resets=resets,endpoint_audit_max_C_bond=peak,endpoint_refresh_updates=iters,endpoint_min_lower=min_gap,
                      endpoint_max_eta=max_eta,actual_stage_sign_tests=tests,actual_stage_refresh_updates=actual,
                      audit_seconds=perf_counter()-clock))
    with (OUT.parent/"coherent_conditioning.csv").open("w") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=="__main__":main()
