"""Check the archived controller data and build the cross-study run manifest."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from importlib.metadata import version
import platform
import numpy as np

from .experiments import design,load_case,summarize,write_summary,OUT
from .baseline import cases as old_cases


def jsonlines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def main():
    write_summary()
    manifest=[]
    counters=Counter()
    errors=Counter()
    for s in design():
        data=load_case(s)
        result=summarize(s)
        manifest.append(dict(family="general_root",name=s.name,status=result["status"],target=s.stop,
                             attained=result["attained_time"],reason=result["failure_reason"]))
        checkpoint=0.
        observed=[]
        for row in data:
            kind=row["kind"]
            counters[kind]+=1
            if kind in ("rejected","failed"):
                assert row["time"]==checkpoint
            if kind=="accepted":
                assert row["start"]==checkpoint and row["time"]>checkpoint
                checkpoint=row["time"]
            if kind in ("accepted","initial"):
                if row["observation"]:
                    observed.append(row["time"])
                m=row["metrics"]
                for k in ("trace_drift","sign_identity_residual","absolute_move_identity_residual"):
                    errors[k]=max(errors[k],abs(m[k]))
                errors["witness_inequality_violation"]=max(errors["witness_inequality_violation"],
                                                          m["negative_norm"]-m["witness_distance"])
                assert row["actual_root_bond"]<=row["chi_x"] and row["actual_witness_bond"]<=row["chi_h"]
        np.testing.assert_array_equal(observed,s.times()[:len(observed)])
        if result["status"]=="complete":
            assert observed[-1]==s.stop and len(observed)==len(s.times())
        else:
            assert result["final_cp"] is None and checkpoint<s.stop
    assert max(errors.values())<1e-10
    for r in jsonlines(OUT/"strict_summary.jsonl"):
        with gzip.open(OUT/"strict"/(r["case"]+".jsonl.gz"),"rt") as f:
            for l in f:
                v=json.loads(l)
                if v.get("accepted"):
                    assert v["bound"]<=r["tolerance"]
        manifest.append(dict(family="strict_hybrid",name=r["case"],status=r["status"],
                             target=r["requested_time"],attained=r["attained_time"]))
    from .scan_runs import design as scan_design
    for c in scan_design():
        with gzip.open(OUT/"scan"/"runs"/c.filename,"rt") as f:
            r=json.loads(next(f))
        manifest.append(dict(family="invariant_scan",name=c.filename,status=r["status"],
                             target=c.times[-1],attained=r["attained"]))
    if (OUT/"scan/general.csv").exists():
        with (OUT/"scan/general.csv").open() as f:
            for r in csv.DictReader(f):
                manifest.append(dict(family="general_larger_ring",name=r["log"],
                                     status=r["status"],target=8.,attained=float(r["attained"])))
    replay=jsonlines(OUT/"replay.jsonl")
    assert len(replay)==len(list(old_cases()))
    for r in replay:
        assert max(r["max_differences"].values())<1e-10
        manifest.append(dict(family="new_replay",name=r["case"],status="complete"))
    for rel,family,label in (("frozen.jsonl","frozen_force","snapshot"),
                             ("adaptive_frozen_witness.jsonl","frozen_witness","snapshot"),
                             ("projected_product_pcg.jsonl","projected_preconditioner","snapshot")):
        for r in jsonlines(OUT/rel):
            manifest.append(dict(family=family,name=r[label],status=r.get("status","complete"),
                                 backend=r.get("backend"),chi_h=r.get("chi_h")))
    for r in jsonlines(OUT/"reference_checks.jsonl"):
        manifest.append(dict(family="reference_crosscheck",name=r["model"],n=r["n"],time=r["time"],status="complete"))
    for r in json.loads((OUT/"scan/reference_checks.json").read_text()):
        manifest.append(dict(family="population_lumping_crosscheck",name="uniform_odd",n=r["n"],alpha=r["alpha"],time=r["time"],status="complete"))
    manifest.append(dict(family="switched_pump",name="fill_former_dark_orbital",status="complete",
                         target=.048,attained=.048))
    manifest.append(dict(family="stored_support_audit",name="all_constrained_bridge_inputs",status="complete"))
    manifest.extend([dict(family="optional",name="general_MPO_N10_N12_long_grid",status="skipped",
                          reason="dense operator, eigenspectrum and witness diagnostics; diagonal invariant scan covers these sizes"),
                     dict(family="optional",name="N14_N16",status="skipped",reason="size extension beyond the selected four-size grid"),
                     dict(family="optional",name="generic_interacting_model",status="skipped",
                          reason="priority given to the three requested physical models")])
    (OUT/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))
    report=dict(environment=dict(host=platform.platform(),machine=platform.machine(),python=platform.python_version(),
                packages={k:version(k) for k in ("numpy","scipy","matplotlib","pytest")},blas_threads=1,
                numpy_blas=np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]),
                general_root_record_counts=dict(counters),worst_roundoff=dict(errors),
                family_counts=dict(Counter(r["family"] for r in manifest)),
                status_counts={family:dict(Counter(r["status"] for r in manifest if r["family"]==family))
                               for family in sorted({r["family"] for r in manifest})})
    (OUT/"integrity.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
