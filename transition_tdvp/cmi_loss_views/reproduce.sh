#!/usr/bin/env bash
# Run from anywhere in this checkout. All inputs are in the original archive.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
module=transition_tdvp.cmi_loss_views
python_bin=${PDF_PY:-python3}
if [[ -z ${PDF_PY:-} ]] && ! python3 -c 'import reportlab, pypdf, PIL' 2>/dev/null; then
    bundled="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
    if [[ -x "$bundled" ]]; then python_bin=$bundled; fi
fi
"$python_bin" -m unittest discover -s transition_tdvp/cmi_loss_views -t . -v
"$python_bin" -m "$module" "$@"
