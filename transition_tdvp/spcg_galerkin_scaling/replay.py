"""Repeat a selection of the historical controls without writing into earlier datasets."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from factor_tdvp.tangent_solver import matrix
from ..adaptive_stabilized.baseline import replay as fixed_replay, cases as fixed_cases
from ..adaptive_stabilized.controller import evolve,Config
from ..adaptive_stabilized.experiments import design,load_case
from ..adaptive_stabilized.switched_pump import measure
from ..exact_solver_comparison.diagnostics import Scorer

OUT=Path(__file__).with_name("results")


def replay(spec):
    stored=load_case(spec)
    config=stored[0]["config"].copy()
    if config["h_max"] is None:
        config["h_max"]=float("inf")
    scores={}
    new=[]
    for row,cp in evolve(spec.model_instance(),spec.times(),Config(**config)):
        if row["kind"] in ("initial","accepted"):
            if cp.chi_x not in scores:
                scores[cp.chi_x]=Scorer(spec.model_instance(),cp.chi_x)
            metrics=scores[cp.chi_x].score(cp.time,matrix(cp.x),matrix(cp.h))
            new.append((cp.time,metrics["cp_error"]))
    old=[(r["time"],r["metrics"]["cp_error"]) for r in stored if "metrics" in r]
    assert [z[0] for z in new]==[z[0] for z in old]
    return dict(case=spec.name,attained=new[-1][0],requested=spec.stop,attained_cp=new[-1][1],
                complete=new[-1][0]==spec.stop,max_grid_difference=max(abs(a[1]-b[1]) for a,b in zip(new,old)))


if __name__=="__main__":
    specs=[c for c in design() if c.name in ("sw_pcg","sw_adaptive_bond","s120_gal","s120_pcg","fermion_pcg","fermion_c2_exact","fermion_c2_exact_projected")]
    with ProcessPoolExecutor(3) as pool:
        adaptive=list(pool.map(replay,specs))
        fixed=list(pool.map(fixed_replay,[c for c in fixed_cases() if
                   (c.model=="swssb" and c.arm=="I" and c.alpha==.44 and c.constraint in ("none","odd_operator"))
                   or (c.model=="s120" and c.arm in ("II","EII") and c.maxiter==100)
                   or (c.model=="fermion" and c.stop==.002)]))
    (OUT/"baseline_checks.json").write_text(json.dumps(dict(adaptive=adaptive,fixed=fixed,
                                             later_opening=measure()),allow_nan=False)+"\n")
