#!/usr/bin/env bash
# From the repository root. Every mode uses fresh output and checkpoint directories.
set -euo pipefail
F=transition_tdvp/unified_four_regimes
f=transition_tdvp.unified_four_regimes
D=transition_tdvp/multilayer_scaling
d=transition_tdvp.multilayer_scaling
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
out=$(mktemp -d "${TMPDIR:-/tmp}/multilayer.XXXXXXXX")
export STUDY_OUT="$out/rebuilt" MULTI_SCRATCH="$out/cache" MPLCONFIGDIR="$out/mpl"
export XDG_CACHE_HOME="$out/cache"
mkdir -p "$STUDY_OUT" "$MULTI_SCRATCH" "$MPLCONFIGDIR"
PDF_PY=${PDF_PY:-python3}
echo "Outputs in $out"
for file in design extension policies; do
    shasum -a 256 -c "$D/$file.sha256"
done
case "${1:-verify}" in
tests)
    python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity transition_tdvp/context_corrected_lift transition_tdvp/adaptive_support_bond_lift transition_tdvp/predictor_drift_lift transition_tdvp/causal_sweep_lift "$D" transition_tdvp/interacting_scaling transition_tdvp/study_b_prepared_siip "$F"
    exit ;;
archive)
    shasum -a 256 -c "$F/distribution.sha256" >"$out/hash"
    python3 -Bu -m "$f.physical"
    python3 -Bu -m "$f.independent"
    python3 -Bu -m "$f.audit" --physical
    mkdir "$out/redraw"
    cp "$F/per_map.csv" "$out/redraw/"
    python3 -Bu -m "$f.figure" "$out/redraw"
    for ext in pdf png
    do
        cmp "$F/four_regimes.$ext" "$out/redraw/four_regimes.$ext"
    done
    echo "Archival PDF and PNG match"
    python3 -Bu -m "$f.run" "$out/replay"
    python3 -Bu -m "$f.audit" --folder "$out/replay" --write
    python3 -Bu -m "$f.compare" "$out/replay"
    python3 -Bu -m "$f.figure" "$out/replay"
    "$PDF_PY" "$F/check_exports.py" "$out/replay"
    echo "Verified archival replay"
    exit ;;
verify)
    if test -e "$D/distribution.sha256"; then
        shasum -a 256 -c "$D/distribution.sha256" > "$out/hashes"
    fi
    cp -R "$D"/{inputs,runs,scores,restart.csv} "$STUDY_OUT/"
    python3 -Bu -m "$d.tables"
    python3 -Bu -m "$d.audit"
    for csv in per_map summary matched serial completion; do
        cmp "$D/$csv.csv" "$STUDY_OUT/$csv.csv"
    done ;;
smoke)
    python3 -Bu -m "$d.prepare" 11c
    python3 -Bu -m "$d.run" s11c-5
    python3 -Bu -m "$d.grade" s11c-5
    python3 -Bu - <<'PY'
from transition_tdvp.multilayer_scaling.config import OUT,HERE,read,METHODS
def rows(path):
    return read(path/"scores/s11c-5.gz")["rows"]
a,b=rows(OUT),rows(HERE)
assert len(a)==len(b)==26
for m in METHODS:
    assert all(x[m]["point"]==y[m]["point"] and abs(x[m]["raw"]-y[m]["raw"])<1e-7 for x,y in zip(a,b))
print("Fresh 11-spin split replay agrees on all 50 signed grades")
PY
    exit ;;
fresh)
    # The committed input files fix the physical gauge across machines.
    cp -R "$D/inputs" "$STUDY_OUT/"
    python3 -Bu -m "$d.run"
    python3 -Bu -m "$d.grade"
    python3 -Bu -m "$d.extra"
    python3 -Bu -m "$d.variants" all
    python3 -Bu -m "$d.serial"
    python3 -Bu -m "$d.restart"
    python3 -Bu -m "$d.tables"
    python3 -Bu -m "$d.audit" --snapshots
    ;;
observers)
    python3 -Bu -m "$d.prepare"
    for test in compact extended driven; do
        python3 -Bu -m "$d.${test}_test"
    done
    exit ;;
*) echo "Expected verify, smoke, tests, archive, observers or fresh" >&2; exit 2 ;;
esac
python3 -Bu -m "$d.figures"
"$PDF_PY" "$D/check_exports.py" "$STUDY_OUT/figures"
if [[ ${1:-verify} == verify ]]; then
    cmp "$D/figures/checks.json" "$STUDY_OUT/figures/checks.json"
    echo "Published CSV and figure data checks reproduced"
fi
