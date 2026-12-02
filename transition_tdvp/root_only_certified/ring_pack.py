"""Losslessly consolidate historical per-core trajectory archives into per-snapshot blocks."""
from pathlib import Path
import numpy as np
from .ring_native import OUT,Case,load,fetch,pack


def main():
    for f in sorted(OUT.glob("*/path.npz")):
        case=f.parent
        if not (case/"run.jsonl.gz").exists():continue
        # A published certificate can identify the original ZIP bytes.
        if (case/"certificate.jsonl.gz").exists() or (OUT.parent/"rational_ring"/(case.name+".json")).exists():continue
        with np.load(f) as data:
            if "q0" in data:continue
            rows=load(case);n=rows[0]["case"]["n"];out={}
            for r in rows:
                if "checkpoint" not in r:continue
                k=r["checkpoint"]
                x=fetch(data,k,n)
                out[f"x{k}"],out[f"q{k}"]=pack(x)
                y=fetch(out,k,n)
                if any(not np.array_equal(v,w) for v,w in zip(x.a+x.q,y.a+y.q)):raise ValueError(f)
        tmp=f.with_name("repacked.tmp.npz")
        np.savez_compressed(tmp,**out);tmp.replace(f)

if __name__=="__main__":main()
