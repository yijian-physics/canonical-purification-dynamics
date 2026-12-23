#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D=transition_tdvp/residual_adaptive
mod=transition_tdvp.residual_adaptive
py=${PYTHON:-python3}

pdf=${PDF_PY:-$py}
if [[ -z ${PDF_PY:-} ]] && ! "$pdf" -c 'import pypdf,reportlab' 2>/dev/null; then
    bundled="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    if [[ -x "$bundled" ]]; then pdf="$bundled"; fi
fi
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset AD_OUT DRIVE_OUT STUDY_OUT ACC_OUT KEEP_BLOCK
scratch=$(mktemp -d "${TMPDIR:-/tmp}/residual-adaptive.XXXXXXXX")
echo "Scratch directory $scratch"
export XDG_CACHE_HOME="$scratch/cache" MPLCONFIGDIR="$scratch/mpl" DRIVE_WORK="$scratch/work"
export SCALE_OUT="$PWD/$D/data" PLOT_OUT="$PWD/$D/figures"
export RA_OUT="$SCALE_OUT"
if [[ -f /opt/homebrew/etc/fonts/fonts.conf ]]; then export FONTCONFIG_FILE=/opt/homebrew/etc/fonts/fonts.conf; fi
module() {
    local name=$1
    shift
    "$py" -Bu -m "$mod.$name" "$@"
}
draw() {
    module plots
    "$pdf" "$D/assemble.py"
}
audit() {
    module test_engine
    module observe_check check
    module old_score check
    module old_strong check
    module old_grade check
    module old_replay check
    module circuit_check data
    module tables check
    "$pdf" "$D/assemble.py" check
}
case ${1:-check} in
    check)
        module verify hash
        audit
        module verify check
        ;;
    plots)
        export PLOT_OUT="${2:-$scratch/figures}"
        draw
        echo "Figures at $PLOT_OUT"
        ;;
    fresh)
        export SCALE_OUT="$scratch/data" PLOT_OUT="$scratch/figures"
        export RA_OUT="$SCALE_OUT"
        module old_stream freeze
        module old_strong freeze
        module run freeze
        module observe_check rebuild
        module old_run
        module old_score
        module old_replay
        module old_strong
        module old_strong tables
        module old_stream
        module old_grade
        module old_stream 11bweak:2 11bweak:3 13dweak-tail1500:2 13dweak-tail1500:3 11dweak-short:2 11dweak-short:3
        module old_stream 47bhalf-published:2 47bhalf-published:3 63bweak:2 63bweak:3 11dhalf-published:2 11dhalf-published:3
        module old_grade ready
        module old_grade tables
        module run batch
        module circuit_check run
        module circuit_online
        module tables
        draw
        audit
        module verify fresh
        ;;
    *)
        echo "Use check, plots [destination] or fresh" >&2
        exit 2
        ;;
esac
