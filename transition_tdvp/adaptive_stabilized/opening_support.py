"""Independently check stored factors on archived, support-constrained opening paths."""
from collections import Counter
import gzip
import json

from factor_tdvp.tangent_solver import matrix
from ..benchmarks import get_model
from .controller import Config, Structure, _interval, initial, norm
from .experiments import LOGS, OUT


def collect():
    seen={}
    applied=Counter()
    for filename in sorted(LOGS.glob("*.jsonl.gz")):
        with gzip.open(filename,"rt") as f:
            header=json.loads(next(f))
            model_name=header["case"]["model"]
            n=header["case"]["n"]
            rule=header["config"]["support"]
            for line in f:
                record=json.loads(line)
                for path in record.get("paths",[]):
                    if path["repair"]:
                        new=path["post_repair_forbidden"]
                        old=path["witness"]["sector_before"]
                        if new>old+1e-12:
                            raise ValueError("post-storage repair violates the original sector guard")
                        applied["stored_repair_proposals_checked"]+=1
                    if not path["opening"]:
                        continue
                    if rule=="none":
                        applied["openings_without_structural_mask"]+=1
                        continue
                    if path["start"]!=0:
                        raise ValueError("a later constrained opening needs its numerical incoming checkpoint")
                    key=(model_name,n,rule,path["width"],record["chi_x"],record["chi_h"])
                    if key not in seen:
                        model=get_model(model_name,n,header["case"]["alpha"])
                        cfg=Config(chi_x=record["chi_x"],chi_h=record["chi_h"],support=rule)
                        structure=Structure(n,rule)
                        base=initial(model,cfg,structure)
                        output,trial,_=_interval(model,base,path["width"],cfg,structure,record["local_tolerance"])
                        x,h=matrix(output.x),matrix(output.h)
                        seen[key]=dict(model=model_name,n=n,support=rule,time=0.,width=path["width"],
                                       chi_x=cfg.chi_x,chi_h=cfg.chi_h,root_defect=norm(x-structure.project(x)),
                                       factor_defect=norm(h-structure.project(h)),trial_reasons=trial["reasons"],
                                       instances=0,cases=[])
                    row=seen[key]
                    if row["trial_reasons"]!=path["reasons"]:
                        raise ValueError("replayed opening differs from archive")
                    row["instances"]+=1
                    if header["case"]["name"] not in row["cases"]:
                        row["cases"].append(header["case"]["name"])
                    applied["masked_opening_paths"]+=1
    return dict(counts=dict(applied),comparison="Frobenius norm of H - P H P after the stated factor cut",
                inputs=list(seen.values()))


if __name__=="__main__":
    result=collect()
    (OUT/"opening_factor_support.json").write_text(json.dumps(result,indent=2)+"\n")
