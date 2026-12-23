#!/usr/bin/env bash
# Run from the repository root. No changes to committed results.
set -euo pipefail
D=transition_tdvp/accumulation_control
d=transition_tdvp.accumulation_control
A=transition_tdvp/multilayer_scaling
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "${TMPDIR:-/tmp}/accumulation.XXXXXXXX")
export MULTI_SCRATCH="$out/work" ACC_OUT="$out/tables" MPLCONFIGDIR="$out/mpl" XDG_CACHE_HOME="$out/cache"
unset STUDY_OUT
mkdir -p "$ACC_OUT/development" "$MULTI_SCRATCH" "$MPLCONFIGDIR"
PDF_PY=${PDF_PY:-python3}
echo "Working directory $out"
for file in plan frozen resource economy; do shasum -a 256 -c "$D/$file.sha256"; done
mode=${1:-verify}
case "$mode" in
tests)
    unset ACC_OUT
    bash "$A/reproduce.sh" tests
    python3 -Bu -m pytest -q -p no:cacheprovider "$D"
    exit ;;
baseline)
    for step in verify smoke tests; do bash "$A/reproduce.sh" "$step"; done
    out=$MULTI_SCRATCH
mkdir -p "$out/control"; cp -R $A/inputs "$out/control"; export STUDY_OUT=$out/control; python3 -Bu - <<'PY'
from transition_tdvp.multilayer_scaling import config as a, run,grade,restart
for i,(k,d) in enumerate([("r9d",1),("s11c-5",5),("s11c-20",20),("r11c",1)]):
 j=dict(a.JOBS[k],reps=1,depth=d)
 run.launch(k,j,i);grade.grade(k,j)
 for m in a.METHODS:
  orig=a.read(a.HERE/'runs'/f'{k}-{m}-1.gz')
  assert all(x["output"]==y["output"] for x,y in zip(a.read(a.rawlog(k,m))['calls'],orig['calls']))
 print("exact hashes",k)
for x in restart.rows('r9d',[2]):
 print(x['method'],x['fresh'])
PY
    exit ;;
verify)
    if test -f "$D/distribution.sha256"; then
        shasum -a 256 -c "$D/distribution.sha256" > "$out/digests"
    fi
    cp -R "$D"/{inputs,runs,scores,restart.csv,seed_restart.csv,history.csv} "$ACC_OUT/"
    cp "$D/development/restart.csv" "$ACC_OUT/development/"
    python3 -Bu -m "$d.serial"
    python3 -Bu -m "$d.resource"
    python3 -Bu -m "$d.economy"
    ;;
smoke)
    python3 -Bu -m "$d.run" lift,siip,depth,local,projected s11c-5
    python3 -Bu -m "$d.grade" s11c-5
    python3 -Bu - <<'PY'
from transition_tdvp.accumulation_control.design import OUT,HERE,read,ARMS
def rows(path):
    return read(path/"scores/s11c-5.gz")["rows"]
a,b=rows(OUT),rows(HERE)
assert len(a)==len(b)==26
for m in ARMS:
    assert all(x[m]["point"]==y[m]["point"] and abs(x[m]["raw"]-y[m]["raw"])<1e-7 for x,y in zip(a,b))
print("Fresh replay agrees at setup and on all 125 signed grades")
PY
    exit ;;
fresh)
    # Keep the original gauge. Regenerate mixed.npz separately via the external module if needed.
    cp -R "$D/inputs" "$ACC_OUT/"
    python3 -Bu -m "$d.run" lift,siip,depth,local,projected
    python3 -Bu -m "$d.grade"
    python3 -Bu -m "$d.ablate"
    python3 -Bu -m "$d.resource" --run
    python3 -Bu -m "$d.economy" --run
    python3 -Bu -m "$d.economy" --run --transfer
    python3 -Bu -m "$d.economy"
    python3 -Bu -m "$d.serial" --run
    STUDY_OUT="$ACC_OUT" python3 -Bu -m "$d.restarts" --baseline
    python3 -Bu -m "$d.restarts"
    python3 -Bu -m "$d.seed_restart" --run
    python3 -Bu -m "$d.lift_probes"
    ;;
*) echo "Use verify, smoke, tests, baseline or fresh"; exit 2 ;;
esac
python3 -Bu -m "$d.tables"
python3 -Bu -m "$d.comparison"
python3 -Bu -m "$d.restarts" --verify
python3 -Bu -m "$d.seed_restart"
python3 -Bu -m "$d.control_audit" --full
if test "$mode" = fresh; then
    python3 -Bu -m "$d.audit" --record --snapshots
else
    python3 -Bu -m "$d.audit"
    for table in summary completion ablation per_map timings regression matched cost fixed_cost resource resource_events resource_completion economy economy_events economy_completion comparison seed_matched transitions; do
        cmp "$D/$table.csv" "$ACC_OUT/$table.csv"
    done
    "$PDF_PY" "$D/check_exports.py" "$D/figures"
fi
python3 -Bu -m "$d.figures"
"$PDF_PY" "$D/check_exports.py" "$ACC_OUT/figures"
if test "$mode" = verify; then
    cmp "$D/figures/checks.json" "$ACC_OUT/figures/checks.json"
    echo "All measurement tables and figure inputs reproduced"
fi
