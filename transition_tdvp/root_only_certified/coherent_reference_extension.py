"""Reference-only cut bounds in the physical site ordering, outside native evolution."""
import csv
from itertools import product
from time import perf_counter
import numpy as np
from .coherent_native import OUT
from ..spcg_galerkin_scaling.coherent_reference import gaussian_spectra,gaussian_root_mpo,gaussian_cmi
from ..coherent import spin_interval_xbasis,entropy


def main():
    rows=[]
    for n,t in product((10,16,32,48,64),(.001,.02,.5,2.,8.)):
        clock=perf_counter()
        cuts=gaussian_spectra(n,t)
        row=dict(model="fermion",n=n,time=t,observable="purified Slater cuts",cut_count=len(cuts),
                 max_entropy=max(c["entropy"] for c in cuts))
        for eps in (.01,.001,.0001):
            necessary=[]
            for c in cuts:
                tail=np.r_[np.cumsum((np.asarray(c["top_schmidt"])**2)[::-1])[::-1],0.]+c["discarded_mass"]
                choices=np.flatnonzero(tail<=eps*eps)
                necessary.append(int(choices[0]) if len(choices) else len(tail))
            row["necessary_"+str(eps)]=max(necessary)
        if n in (10,16) and t==.5:
            _,allow=gaussian_root_mpo(n,t,32);row["gaussian_cap32_root_tail_allowance"]=allow
        cm=gaussian_cmi(n,t)
        row.update(cmi_geometry="single-site centered A,C",cmi_buffer1=cm[1],cmi_buffer4=cm[4],seconds=perf_counter()-clock)
        rows.append(row)
    # Infinite-chain interval S125 is translation invariant. These are exact
    # *local* marginals at every N>=6; never a global root score.
    for t in (.001,.02,.5,2.,8.):
        clock=perf_counter()
        e={i:entropy(spin_interval_xbasis(i,t)) for i in range(1,7)}
        row=dict(model="s120",n="interval",time=t,observable="S125 interval marginals",
              cmi_geometry="single-site A,C",cmi_buffer1=2*e[2]-e[1]-e[3],cmi_buffer4=2*e[5]-e[4]-e[6],
              seconds=perf_counter()-clock)
        rows.append(row)
    with (OUT.parent/"coherent_reference_extension.csv").open("w") as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

if __name__=="__main__":main()
