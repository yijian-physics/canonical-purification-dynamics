"""Build the endpoint index, including flags, acceptance counts and reference accuracy."""
from collections import Counter
from dataclasses import asdict
import csv
import gzip
import json
from pathlib import Path

from .run import cases, RESULTS

GROUPS=("primary","hybrid_controls","witness","sector","swssb","coherent","size","rate_controls","additional")


def all_cases():
    return {c.key():c for group in GROUPS for c in cases(group)}


def trajectory_path(case):
    return RESULTS/"trajectories"/(case.key()+".jsonl.gz")


def read(case):
    with gzip.open(trajectory_path(case),"rt") as f:
        return [json.loads(l) for l in f]


def summarize(case):
    rows=read(case)
    steps=[r for r in rows if r["kind"]!="initial"]
    final=steps[-1]
    fits=[r["witness_fit"] for r in steps if "witness_fit" in r]
    stages=[s for r in steps for s in r["stages"]]
    flags=Counter(s["force"].get("status","proposal") for s in stages)
    certs=[(r["time"],r["certificate"]) for r in steps if "certificate" in r]
    summaries=asdict(case)
    summaries.update({k:v for k,v in final["metrics"].items() if k not in ("observed","reference")})
    summaries.update(trajectory=trajectory_path(case).name,force_stages=len(stages),
                     force_flags=sum(1 for s in stages if s["force"].get("status") not in (None,"converged","proposal","two_anchor_proposals")),
                     force_status=json.dumps(flags,sort_keys=True),opening_intervals=sum("opening" in r for r in steps),
                     postprep_openings=sum("opening" in r and r["kind"]=="step" for r in steps),
                     repairs_accepted=sum(w.get("repair_accepted",False) for w in fits),
                     physical_corrections=sum(w.get("accepted_corrections",0) for w in fits),
                     hybrid_predictors=sum(w.get("used_predictor",False) for w in fits),
                     hybrid_budget_misses=sum(w.get("status")=="budget_exhausted" for w in fits),
                     certification_checks=len(certs),first_failed_certificate=next((t for t,c in certs if not c["within_requested_bound"]),None),
                     certificate_bound=certs[-1][1]["bound"] if certs else None,
                     max_abs_sign_identity_error=max(abs(r["metrics"]["sign_identity_residual"]) for r in rows),
                     max_abs_move_identity_error=max(abs(r["metrics"]["absolute_move_identity_residual"]) for r in rows),
                     first_negative=next((r["time"] for r in rows if r["metrics"]["negative_norm"]>1e-8),None))
    return summaries


def main():
    output=RESULTS/"endpoints.csv"
    records=[summarize(c) for c in all_cases().values()]
    fields=list(dict.fromkeys(k for row in records for k in row))
    with output.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return records


if __name__=="__main__":
    main()
