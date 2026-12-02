"""Sharper native unsigned-root telescope using only interval Frobenius defects."""
import csv
import gzip
import json
from math import exp,sqrt
from pathlib import Path
import numpy as np
from .ring_native import OUT,Case,load,fetch
from .ring_tt import positivity


def compose(c,records,initial_lower):
    total=records[0]["cp"];lower=initial_lower;t=0.;rows=[]
    for r in records[1:]:
        if "t" not in r:continue
        if "root_lower" not in r:break
        integrals=r.get("fro_integral")
        if integrals is None:
            # Older receipts store exactly sqrt(rank) times the same Frobenius
            # integral, including sqrt(rank) times each compression allowance.
            integrals={k:v["rank_fro"]/sqrt(r["rank_bound"]) for k,v in r["bounds"].items()}
        h=r["t"]-t
        if r["root_lower"]<=0:break  # this implementation uses an explicit PSD sign proof
        # No-event survival of the incoming numerical ensemble, not of a reference.
        denominator=r["root_lower"]+max(0.,lower)*exp(-c.n*h/2)
        gamma=c.n*(1-c.alpha)
        df=exp(gamma*h/2)*min(integrals.values())/denominator
        local=min(sqrt(r["density_bound"]),df);total+=local
        rows.append(dict(case=c.name,n=c.n,chi=c.chi,arm=c.arm,t=r["t"],upper=min(r["cp"],total),
                         cumulative_unsigned=total,original=r["cp"],local_unsigned=local,
                         fro_over_gap=df,denominator=denominator))
        lower=r["root_lower"];t=r["t"]
    return rows


def main():
    rows=[]
    for p in sorted(OUT.glob("*/certificate.jsonl.gz")):
        with gzip.open(p,"rt") as f:rr=[json.loads(z) for z in f]
        if not rr[0].get("initial_moments") or len(rr)<3:continue
        c=Case(**load(p.parent)[0]["case"])
        with np.load(p.parent/"path.npz") as data:lo,_,_=positivity(fetch(data,0,c.n))
        rows.extend(compose(c,rr,lo))
    if rows:
        with (OUT.parent/"ring_root_telescope.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),"intervals")


if __name__=="__main__":main()
