"""Index replayable trajectories, observer collections, environment and file fingerprints."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import numpy as np
import scipy
from .general import OUT,LOG

BASE="48b9ca200883e5cb284f910e9c44ef4bbfbbdd54"
PREFIX="python3 -m transition_tdvp.spcg_galerkin_scaling."


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()


def run():
    root=OUT.parent
    code=subprocess.check_output(["git","log","-1","--format=%H","--",str(root/"*.py"),str(root.parent/"adaptive_stabilized"/"controller.py")],text=True).strip()
    env=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,architecture=platform.machine(),
             system=platform.system(),system_release=platform.release(),threads_per_process=1,
             implementation_revision=code,base_revision=BASE)
    (OUT/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
    records=[]
    stats={r["id"]:r for r in csv.DictReader(open(OUT/"general_endpoints.csv"))}
    for f in sorted(LOG.glob("*.gz")):
        with gzip.open(f,"rt") as stream:meta=json.loads(stream.readline())
        s=meta["spec"];a=stats[f.name]
        records.append(dict(tier="general_dense_validation",parameters=s,config=meta["config"],status=a["status"],
               attained=float(a["attained"]),requested=s["stop"],reason=a["reason"],
               max_realized_X=int(a["max_realized_root"]),max_realized_H=int(a["max_realized_factor"]),
               reference="exact model/finite precision; dense signed root at every accepted checkpoint",
               command=PREFIX+"general --workers 1 --refresh --case "+shlex.quote(json.dumps(s,separators=(",",":"))),
               path=str(f.relative_to(root)),sha256=digest(f)))
    ring_index=OUT/"ring"/"manifest.jsonl"
    for line in ring_index.read_text().splitlines():
        v=json.loads(line)
        case={k:v[k] for k in ("n","alpha","chi","method","stop","tol","rtol","fixed","prep")}
        replay="from transition_tdvp.spcg_galerkin_scaling.ring_runs import Case,run;run(Case(**"+repr(case)+"),refresh=True)"
        records.append(dict(v,tier="ring_explicit_populations",command="python3 -c "+shlex.quote(replay)))
    for r in csv.DictReader(open(OUT/"tensor_summary.csv")):
        f=OUT/"tensor"/r["case"]
        if not f.exists():raise ValueError(str(f))
        records.append(dict(tier="tensor_network",path=str(f.relative_to(root)),sha256=digest(f),**r))
    for f in sorted((OUT/"ring"/"references").glob("*.gz")):
        with gzip.open(f,"rt") as stream:head=json.loads(stream.readline())
        records.append(dict(tier="ring_independent_reference",n=head["n"],alpha=head["alpha"],prep=head["prep"],
            path=str(f.relative_to(root)),sha256=digest(f),command=PREFIX+"ring_reference --sizes "+str(head["n"])))
    observer_files={"baseline_checks.json":"replay","coherent_reference.jsonl.gz":"coherent_reference",
        "coherent_overlap.jsonl":"coherent_checks overlaps","gaussian_reference_resources.jsonl":"coherent_checks overlaps",
        "coherent_resets.jsonl":"coherent_checks resets","coherent_representation.jsonl":"representation",
        "gaussian_refinement.jsonl":"large_observers gaussian","spin_large_marginals.jsonl":"large_observers spin",
        "force_comparisons.jsonl":"frozen_comparison --group all","native_frozen_costs.jsonl":"frozen_native",
        "projection_controls.jsonl":"projection_controls","ring_quantum_cross.jsonl":"ring_quantum_cross",
        "growth_windows.csv":"growth","coherent_thresholds.csv":"analysis","tensor_observations.csv":"tensor_summary",
        "ring/reset_perturbation.jsonl":"ring_resets","ring/ttsvd_controls.jsonl":"ring_controls"}
    for name,cmd in observer_files.items():
        f=OUT/name
        records.append(dict(tier="observer_or_aggregate",path=str(f.relative_to(root)),sha256=digest(f),command=PREFIX+cmd))
    for r in records:r.update(base_revision=BASE,implementation_revision=code)
    with open(OUT/"manifest.jsonl","w") as stream:
        for r in records:stream.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
    return len(records)


if __name__=="__main__":print(run(),"indexed datasets")
