#!/usr/bin/env bash
# No solver runs or writes to the archive in check mode.
set -euo pipefail
cd "$(dirname "$0")/../.."
D=transition_tdvp/noncommuting_drive
d=transition_tdvp.noncommuting_drive
base=4f9f97a822296645eac329b08bbfec2f3ef00194
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset STUDY_OUT ACC_OUT
tmp=$(mktemp -d "${TMPDIR:-/tmp}/drive.XXXXXXXX")
export XDG_CACHE_HOME="$tmp/cache" MPLCONFIGDIR="$tmp/mpl"
py=${PYTHON:-python3}
pdf=${PDF_PY:-$py}
if [[ -z ${PDF_PY:-} ]] && ! "$pdf" -c 'import reportlab,pypdf,PIL' 2>/dev/null; then
    bundled="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    if [[ -x "$bundled" ]]; then pdf=$bundled; fi
fi
export DRIVE_OUT="$PWD/$D/data" DRIVE_WORK="$tmp/work"
fig="$PWD/$D/figures"
if git cat-file -e "$base^{commit}" 2>/dev/null; then
    git diff --exit-code "$base" -- . ":(exclude)$D"
fi
case "${1:-check}" in
  check|--check)
    shasum -a 256 -c "$D/distribution.sha256" > "$tmp/verified"
    echo "Verified $(wc -l < "$tmp/verified") archived files"
    ;;
  fresh)
    export DRIVE_OUT="$tmp/data"
    fig="$tmp/figures"
    echo "Fresh output and checkpoints in $tmp"
    "$py" -Bu -m "$d.launch" freeze
    cmp "$DRIVE_OUT/plan.json" "$D/data/plan.json"
    "$py" -Bu -m "$d.reference" validate
    "$py" -Bu -m "$d.reference"
    "$py" -Bu -m "$d.launch" both
    "$py" -Bu -m "$d.grade"
    "$py" -Bu -m "$d.fresh" both
    "$py" -Bu -m "$d.tails"
    "$py" -Bu -m "$d.replay"
    "$py" -Bu -m "$d.tables"
    "$pdf" -m "$d.figures" --output "$fig"
    ;;
  *) echo "Usage: bash $D/reproduce.sh [check|fresh]" >&2; exit 2 ;;
esac
"$py" -Bu -m "$d.tables" --check
"$py" -Bu -m "$d.tails" --check
"$py" -Bu -m unittest "$d.test_solver" "$d.test_observer" "$d.test_physics" "$d.test_archive"
"$pdf" -m unittest "$d.test_figures"
"$pdf" -m "$d.figures" --output "$fig" --check
