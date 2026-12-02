"""Re-execute the two coherent starting benchmarks with the original controller."""
import gzip
import json
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from factor_tdvp.tangent_solver import matrix
from ..coherent import make_s120,make_fermion
from ..evolution import psd_root
from ..spcg_galerkin_scaling.coherent_reference import gaussian_root_error, spin_density_mpo
from ..spcg_galerkin_scaling.tensor_runs import coherent_seed
from ..spcg_galerkin_scaling.tensor_evolution import evolve,Options
from ..spcg_galerkin_scaling import tensor_runs as previous

OUT=Path(__file__).with_name("results")
def replay(spec):
    name,arm=spec
    suff="_occupied" if name=="fermion" and arm=="S-II-P" else "_refresh" if name=="s120" else ""
    file=Path(previous.__file__).with_name("results")/"tensor"/(f"{name}_N4_{arm}_chi16_h0.0001_k4_adaptive_a0.44_w16_rtol1e-06"+suff+".jsonl.gz")
    with gzip.open(file,"rt") as f:meta,*rows=map(json.loads,f)
    m=(make_fermion if name=="fermion" else make_s120)(4)
    pair,support,start=coherent_seed(m,.001,16,16)
    support.refresh_seed=name=="s120"
    t=perf_counter()
    selected=[]
    cfg=Options(**meta["options"])
    for rec,y in evolve(m,pair,meta["time_grid"],support,cfg):
        if rec["kind"] in ("initial","accepted"):selected.append(y)
    score=[gaussian_root_error(st.x,4,st.t,32)["upper"] if name=="fermion" else
           float(np.linalg.norm(matrix(st.x)-psd_root(matrix(spin_density_mpo(4,st.t))))) for st in selected]
    old=[r["metrics"]["cp_upper"] for r in rows if "metrics" in r]
    return dict(model=name,arm=arm,record=file.name,attained=selected[-1].t,requested=meta["time_grid"][-1],cp=score[-1],
                peak_cp=max(score),max_score_change=max(abs(a-b) for a,b in zip(score,old)),n_checked=len(score),
                same_count=len(score)==len(old),seconds=perf_counter()-t)

if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        records=list(pool.map(replay,[(m,a) for m in ("s120","fermion") for a in ("S-II-P","S-PCG")]))
    (OUT/"coherent_replay.json").write_text(json.dumps(records,indent=2)+"\n")
