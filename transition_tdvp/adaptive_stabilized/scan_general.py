"""Check the general coherence-permitting S-PCG on a subset of the diagonal scan."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import json
from time import perf_counter

from factor_tdvp.tangent_solver import matrix
from ..exact_solver_comparison.diagnostics import Scorer
from ..swssb_relaxation import UniformOddStart
from .controller import Config, evolve
from .experiments import jsonable
from .scan_reference import OUT, TIMES
from .scan_analysis import read_jsonl, write_table


def check(case, refresh=False):
    n,alpha,chi=case
    dest=OUT/"general"/f"S-PCG-N{n}-a{alpha:g}-c{chi}.jsonl.gz"
    if dest.exists() and not refresh:
        return
    cfg=Config(backend="pcg",chi_x=chi,chi_h=chi,atol=1e-4,h0=.2,h_max=.4,support="odd")
    started=perf_counter()
    temp=dest.with_suffix(".part")
    scorer=Scorer(UniformOddStart(n,alpha),chi)
    with gzip.open(temp,"wt") as f:
        def save(row):
            f.write(json.dumps(jsonable(row),allow_nan=False,separators=(",",":"))+"\n")
        save(dict(kind="parameters",n=n,alpha=alpha,chi=chi,config=asdict(cfg),times=TIMES))
        for audit,cp in evolve(UniformOddStart(n,alpha),TIMES,cfg):
            row=dict(audit)
            row.pop("_raw_before_repair",None)
            if row["kind"]=="initial" or (row["kind"]=="accepted" and row["observation"]) or row["kind"]=="failed":
                row["score"]=scorer.score(cp.time,matrix(cp.x),matrix(cp.h) if cp.h else None)
            save(row)
        save(dict(kind="resource",elapsed_seconds=perf_counter()-started))
    temp.replace(dest)


def summarize():
    rows=[]
    for f in sorted((OUT/"general").glob("*.gz")):
        raw=read_jsonl(f)
        head=raw[0]
        obs=[q for q in raw if "score" in q]
        last=obs[-1]
        spec=OUT/"runs"/f"uniform-N{head['n']}-a{head['alpha']:g}-c{head['chi']}-tol0.0001-T0.jsonl.gz"
        d=read_jsonl(spec)
        rows.append(dict(n=head["n"],alpha=head["alpha"],chi=head["chi"],
                         status="failed" if last["kind"]=="failed" else "finished",
                         attained=last["time"],general_final=last["score"]["cp_error"],
                         general_peak=max(o["score"]["cp_error"] for o in obs),
                         specialized_final=d[-1]["score"]["cp"],
                         specialized_peak=max(o["score"]["cp"] for o in d if "score" in o),
                         max_even=max(o["score"]["even_weight"] for o in obs),
                         max_offdiagonal=max(o["score"]["offdiagonal_norm"] for o in obs),
                         accepted=sum(o["kind"]=="accepted" for o in raw),
                         rejected=sum(o["kind"]=="rejected" for o in raw),log=f.name))
    write_table("general.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--sizes",nargs="+",type=int,default=[6,8])
    parser.add_argument("--refresh",action="store_true",help="recompute already completed cases")
    args=parser.parse_args()
    (OUT/"general").mkdir(parents=True,exist_ok=True)
    cases=[(n,a,c) for n in args.sizes for a in (.44,.15,.80) for c in (4,8)]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(check,c,args.refresh) for c in cases]
        for task in as_completed(jobs):
            task.result()
            summarize()
