"""Replay earlier trajectories and check their archived signed root errors."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from ..adaptive_stabilized.baseline import cases as fixed_cases,replay as fixed
from ..adaptive_stabilized.experiments import design
from ..adaptive_stabilized.switched_pump import measure
from ..spcg_galerkin_scaling.replay import replay

OUT=Path(__file__).with_name("results")
OLD=OUT.parent.parent/"spcg_galerkin_scaling"/"results"


def main():
    names={"sw_pcg","s120_gal","fermion_pcg","s120_pcg","sw_adaptive_bond"}
    selected=[s for s in fixed_cases() if (s.model=="swssb" and s.arm=="I" and s.alpha==.44 and s.constraint in ("none","odd_operator"))
              or (s.model=="s120" and s.arm in ("II","EII") and s.maxiter==100) or (s.model=="fermion" and s.stop==.002)]
    with ProcessPoolExecutor(2) as pool:
        adaptive=list(pool.map(replay,[s for s in design() if s.name in names]))
        historical=list(pool.map(fixed,selected))
    with (OLD/"ring"/"bonds.csv").open() as f:
        ranks=[r for r in csv.DictReader(f) if r["n"] in ("12","14") and float(r["alpha"]) in (.15,.44,.8) and
               r["metric"]=="end" and float(r["T"])==8 and float(r["epsilon"])==.001 and r["method"] in ("A-PCG","G-P")]
    with (OLD/"tensor_summary.csv").open() as f:
        prior_native=[r for r in csv.DictReader(f) if r["n"]=="32" and r["completed"]=="True"]
    result=dict(base="a3282c0e75cd012dcf37a73ada6274ea5395e0fa",adaptive=adaptive,historical=historical,
                published_ring_thresholds=ranks,published_native_32=prior_native,switched=measure())
    (OUT/"baselines.json").write_text(json.dumps(result,allow_nan=False)+"\n")


if __name__=="__main__":main()
