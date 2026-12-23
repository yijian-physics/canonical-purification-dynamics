#!/usr/bin/env bash
# No observer or solver runs in check mode. Keep the archived files immutable.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=transition_tdvp/adaptive_drive
d=transition_tdvp.adaptive_drive
C=transition_tdvp/noncommuting_drive
base=b94ba1e3cd0db2ee7fab7600dba27ba12b0210a3
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset DRIVE_OUT ACC_OUT STUDY_OUT
tmp=$(mktemp -d "${TMPDIR:-/tmp}/adaptive-drive.XXXXXXXX")
export XDG_CACHE_HOME="$tmp/cache" MPLCONFIGDIR="$tmp/mpl"
export DRIVE_WORK="$tmp/work" AD_OUT="$PWD/$D/data"
py=${PYTHON:-python3}
pdf=${PDF_PY:-$py}
if [[ -z ${PDF_PY:-} ]] && ! "$pdf" -c 'import reportlab,pypdf,PIL' 2>/dev/null; then
    bundled="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    if [[ -x "$bundled" ]]; then pdf=$bundled; fi
fi
fig="$PWD/$D/figures"
if git cat-file -e "$base^{commit}" 2>/dev/null; then
    git diff --exit-code "$base" -- . ":(exclude)$D"
fi
shasum -a 256 -c "$C/distribution.sha256" > "$tmp/parent"
case "${1:-check}" in
  check|--check)
    shasum -a 256 -c "$D/distribution.sha256" > "$tmp/verified"
    echo "Verified $(wc -l < "$tmp/verified") files and parent archive"
    ;;
  fresh)
    export AD_OUT="$tmp/data"
    fig="$tmp/figures"
    echo "New tables, figures and solver checkpoints in $tmp"
    "$py" -Bu -m "$d.launch" freeze
    cmp "$D/data/plan.json" "$AD_OUT/plan.json"
    "$py" -Bu -m "$d.reference"
    "$py" -Bu -m "$d.floor"
    "$py" -Bu -m "$d.launch" tail30,tail500,tail1500,tail3000,tail5000,tail8000,tail12000
    "$py" -Bu -m "$d.launch" published,short,economy,lean
    "$py" -Bu -m "$d.grade"
    "$py" -Bu -m "$d.repeat"
    "$py" -Bu -m "$d.tables"
    "$py" -Bu -m "$d.audit"
    "$py" -Bu -m "$d.caps"
    "$pdf" -m "$d.figures" --output "$fig"
    ;;
  *) echo "Usage: bash $D/reproduce.sh [check|fresh]" >&2; exit 2 ;;
esac
"$py" -Bu -m "$d.reference" --check
"$py" -Bu -m "$d.caps" --check
"$py" -Bu -m "$d.audit" --check
"$py" -Bu -m unittest "$d.test_adaptive" "$d.test_floor" "$d.test_results"
"$pdf" -m unittest "$d.test_figures"
"$pdf" -m "$d.figures" --output "$fig" --check
