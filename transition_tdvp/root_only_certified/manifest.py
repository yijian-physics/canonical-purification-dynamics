"""Content-addressed index of reproducible numerical evidence. Run after analysis."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import subprocess
import numpy as np
import scipy
from .analysis import OUT,ROOT,records
from .ablations import OUT as LOG,design

BASE="a3282c0e75cd012dcf37a73ada6274ea5395e0fa"
DESIGN="e324d52a4de9935ba9154717f5dd9476b517dbf4"
GROUPS=("train","mesh","strict","strict_extended","stress","held","long","telescope","held_dark")
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def verify():
    planned={t.name for g in GROUPS for t in design(g)}
    for family,table,folder,key in (("ring","ring_cases.csv","ring_native","name"),
                                  ("coherent","coherent_cases.csv","coherent_native","case")):
        archived=({p.parent.name for p in (OUT/folder).glob("*/run.jsonl.gz")} if family=="ring" else
                  {p.name[:-len(".jsonl.gz")] for p in (OUT/folder).glob("*.jsonl.gz")})
        with (OUT/table).open() as f:listed={r[key] for r in csv.DictReader(f)}
        if archived!=listed:raise ValueError(f"{family} table and archive differ: {sorted(archived^listed)[:5]}")
    present={p.name[:-len(".jsonl.gz")] for p in LOG.glob("*.jsonl.gz")}
    missing=planned-present
    if missing:raise ValueError(f"{len(missing)} unfinished or unrecorded experiments: {sorted(missing)[:3]}")
    max_excess=max_density=max_online=0.;checks=online=0
    for path in sorted(LOG.glob("*.jsonl.gz")):
        inp=records(path);spec=inp[0]["spec"];density=None
        for r in inp[1:]:
            for s in r.get("scores",[]):
                max_excess=max(max_excess,s["cp"]-s["cp_bound"])
                max_density=max(max_density,s["rho1"]-s["best_density"])
                checks+=1
            if spec["strict"] and r["kind"] in ("initial","rejected","accepted"):
                if density is not None:
                    if r["kind"]=="rejected":assert density==r["committed_density"]
                    else:assert r["committed_density"]>=density
                if r["kind"]=="accepted":
                    max_online=max(max_online,r["scores"][-1]["cp"]-r["trial_cp_bound"])
                    assert r["trial_cp_bound"]<=spec["strict"]*np.sqrt(min(1,r["t"]/spec["T"]))+1e-12
                    online+=1
                density=r["committed_density"]
    tol=2e-7 # near-kernel eigensquare-root noise in the explicitly diagonalized reference
    assert max(max_excess,max_density,max_online)<tol
    exact=total=0;formal_excess=0.
    for p in sorted((OUT/"rational_ring").glob("*.json")):
        a=json.loads(p.read_text())
        scores=OUT/"ring_native"/a["case"]/"score.jsonl.gz"
        if not scores.exists():continue
        common={x["t"]:x for x in records(scores) if "cp" in x}
        for r in a["rows"]:
            if r["t"] in common:
                formal_excess=max(formal_excess,common[r["t"]]["cp"]-float(r["cp_upper"]))
                total+=1
        exact+=1
    assert formal_excess<1e-12
    positive_telescope=0;native_excess=0.;last=None;physical={}
    for row in csv.DictReader((OUT/"ring_root_telescope.csv").open()):
        if row["case"]!=last:
            last=row["case"];p=OUT/"ring_native"/last/"score.jsonl.gz"
            physical={r["t"]:r["cp"] for r in records(p) if "cp" in r} if p.exists() else {}
        t=float(row["t"])
        if t in physical:
            native_excess=max(native_excess,physical[t]-float(row["upper"]));positive_telescope+=1
    assert native_excess<tol
    return dict(native_telescope_scored=positive_telescope,native_telescope_maximum_excess=native_excess,planned_dense_trials=len(planned),unplanned_sorted=sorted(present-planned),scores_checked=checks,
        dense_signed_excess=max_excess,dense_density_excess=max_density,strict_points_checked=online,
        strict_signed_excess=max_online,rational_archives_compared=exact,rational_scores_compared=total,
        reference_excess_over_formal_bound=formal_excess)


def main():
    (OUT/"verification.json").write_text(json.dumps(verify(),indent=2)+"\n")
    controls=("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS")
    commit=subprocess.check_output(["git","log","-1","--format=%H","--","*.py","../adaptive_stabilized/controller.py"],cwd=ROOT,text=True).strip()
    host=dict(platform=platform.platform(),machine=platform.machine(),python=sys.version,numpy=np.__version__,
              scipy=scipy.__version__,blas_threads={k:os.getenv(k) for k in controls},
              physical_clock="model time",random_seed="deterministic trajectories; unit-test seeds in source",
              base=BASE,predeclared_protocol=DESIGN,implementation=commit,
              slot_accounting="Per-run monotonic wall time; worker RSS may include an earlier case in that process.")
    (OUT/"environment.json").write_text(json.dumps(host,indent=2)+"\n")
    names=(("ablation_summary.csv","dense validation"),("ring_cases.csv","native diagonal TT"),
           ("coherent_cases.csv","native coherent MPO"))
    with (OUT/"manifest.jsonl").open("w") as f:
        for name,tier in names:
            for record in csv.DictReader((OUT/name).open()):
                ident=record.get("file") or record.get("name") or record["case"]
                if tier=="dense validation": archive=LOG/ident
                elif tier=="native diagonal TT": archive=OUT/"ring_native"/ident/"run.jsonl.gz"
                else:archive=OUT/"coherent_native"/ident
                if not archive.exists() and not ident.endswith(".jsonl.gz"):
                    archive=archive.with_name(archive.name+".jsonl.gz")
                if not archive.is_file():raise FileNotFoundError(archive)
                obj=dict(tier=tier,base=BASE,implementation=commit,path=str(archive.relative_to(ROOT)),sha256=digest(archive),run=record)
                f.write(json.dumps(obj,separators=(",",":"))+"\n")
    entries=[]
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.name!="SHA256SUMS" and p.suffix not in (".partial",".pyc",".tmp"):
            entries.append(f"{digest(p)}  {p.relative_to(ROOT).as_posix()}")
    (OUT/"SHA256SUMS").write_text("\n".join(entries)+"\n")


if __name__=="__main__":main()
