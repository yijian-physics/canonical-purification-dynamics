#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
D=transition_tdvp/adaptive_bond_scaling
d=transition_tdvp.adaptive_bond_scaling
py=${PYTHON:-python3}
pdf=${PDF_PY:-$py}
if [[ -z ${PDF_PY:-} ]] && ! "$pdf" -c "import pypdf,PIL,reportlab" 2>/dev/null; then
    bundled="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    if [[ -x "$bundled" ]]; then pdf="$bundled"; fi
fi
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset AD_OUT DRIVE_OUT STUDY_OUT ACC_OUT
tmp=$(mktemp -d "${TMPDIR:-/tmp}/bond-scaling.XXXXXXXX")
echo "Scratch directory $tmp"
export XDG_CACHE_HOME="$tmp/cache" MPLCONFIGDIR="$tmp/mpl" DRIVE_WORK="$tmp/work" SCALE_OUT="$PWD/$D/data"
if [[ -e /opt/homebrew/etc/fonts/fonts.conf ]]; then export FONTCONFIG_FILE=/opt/homebrew/etc/fonts/fonts.conf; fi
fig="$D/figures"
run() { local module=$1; shift; "$py" -Bu -m "$d.$module" "$@"; }
render() {
    mkdir -p "$fig"
    run figures "$tmp/body.pdf"
    "$pdf" "$D/assemble.py" "$tmp/body.pdf" "$fig/comparison.pdf"
    pdftoppm -r 310 -png "$fig/comparison.pdf" "$fig/page"
    "$pdf" "$D/assemble.py" check "$fig/comparison.pdf"
}
case "${1:-check}" in
    check)
        shasum -a 256 -c transition_tdvp/adaptive_drive/distribution.sha256 > "$tmp/parent"
        shasum -a 256 -c "$D/distribution.sha256" > "$tmp/hashes"
        echo "Checked $(wc -l < "$tmp/hashes") scaling files and parent distribution"
        run tables --check
        "$py" -Bm unittest "$d.dimer_test" "$d.windows_test" "$d.large_test" "$d.thirteen_test" "$d.study_test"
        "$pdf" "$D/assemble.py" check "$fig/comparison.pdf"
        ;;
    fresh)
        export SCALE_OUT="$tmp/data"
        fig="$tmp/figures"
        run run freeze
        run reference 9buniform:100 9duniform:100 9bmerged:5 9dmerged:5 9bsplit:5 9dsplit:5 \
            9bzero:5 9dzero:5 9bforty:5 9dforty:5 9bweak:20 9bhalf:20 9dweak:20 9dhalf:20 \
            11bweak:20 11bhalf:20 11dweak:20 11dhalf:20
        run dimer
        run windows
        run thirteen 13dhalf 13dweak
        run thirteen_checks
        for mode in half weak 19bhalfbulk 19bweakbulk; do run clusters "$mode"; done
        run large_checks
        run large_support
        run large_weak
        run large_weak_checks
        run rerun
        run diagnose
        run cap_control
        run tables
        render
        echo "New data in $SCALE_OUT and figures in $fig"
        ;;
    figures)
        fig="$tmp/figures"
        render
        ;;
    *) echo 'Use check, figures or fresh'; exit 2;;
esac
