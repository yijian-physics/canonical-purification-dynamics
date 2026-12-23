#!/usr/bin/env bash
# Run from any directory in the checkout. Point PDF_PY at a second interpreter if needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mod=transition_tdvp.complete_layers
python_bin=$(printenv PYTHON || echo python3)
pdf_bin=$(printenv PDF_PY || echo "$python_bin")
study() {
    local module="$1"
    shift
    "$python_bin" -Bu -m "$mod.$module" "$@"
}
software_checks() {
    "$python_bin" -Bm unittest "$mod.test_layers" "$mod.test_projected"
    study ref_check check
    study large check
    study large_windows check
    study optima check
    study omitted check
}
plots() {
    study plots
    "$pdf_bin" -Bm "$mod.assemble"
}
case "${1:-}" in
    check)
        unset LAYERS_WORK LAYERS_OUT PLOT_OUT
        software_checks
        study verify check
        "$pdf_bin" -Bm "$mod.assemble" check
        ;;
    plots)
        if [ -z "$(printenv PLOT_OUT || true)" ]; then
            PLOT_OUT=$(mktemp -d "$(printenv TMPDIR || echo /tmp)/layerplots.XXXXXXXX")
            export PLOT_OUT
        fi
        echo "Writing plots in $PLOT_OUT"
        plots
        ;;
    fresh)
        base=$(mktemp -d "$(printenv TMPDIR || echo /tmp)/two-baths.XXXXXXXX")
        base=$(cd "$base" && pwd -P)
        echo "Regenerating in $base"
        export LAYERS_WORK="$base/work" LAYERS_OUT="$base/data" PLOT_OUT="$base/figures"
        mkdir -p "$LAYERS_WORK" "$LAYERS_OUT"
        study ref inputs 8 10 12
        for n in 8 10 12; do
            for suffix in 00 01 10 11; do
                study ref run "A$n-$suffix" "B$n-$suffix"
            done
        done
        study ref_check fresh
        study prep 8 10 12
        study large_prep
        study large generate
        study large_windows generate
        study run freeze
        study run batch

        # A separate ordered timing series using the identical plan and input files.
        mkdir "$LAYERS_OUT/serial"
        ln -s "$LAYERS_OUT/refs" "$LAYERS_OUT/serial/refs"
        ln -s "$LAYERS_OUT/plan.json" "$LAYERS_OUT/serial/plan.json"
        "$python_bin" -B -c 'from transition_tdvp.complete_layers.tables import headline,read,PLAN
print(*filter(headline, read(PLAN)["jobs"]),sep="\n")' > "$base/headlines.txt"
        while IFS= read -r tag; do
            LAYERS_OUT="$base/data/serial" study run batch "$tag"
        done < "$base/headlines.txt"
        unlink "$LAYERS_OUT/serial/refs"
        unlink "$LAYERS_OUT/serial/plan.json"
        study optima
        study omitted
        study tables
        software_checks
        study verify
        plots
        echo "Results in $base"
        ;;
    *)
        echo "Use check, plots or fresh." >&2
        exit 2
        ;;
esac
