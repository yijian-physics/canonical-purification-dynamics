# Checking and reproducing ranked runs

Run from the repository root in the study Python environment. The audit and tests read committed files only. They need no scratch snapshots.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
D=transition_tdvp/interacting_scaling/ranked
d=transition_tdvp.interacting_scaling.ranked
shasum -a 256 -c "$D/frozen.sha256"
python3 -B -m "$d.audit"
python3 -B -m pytest -q -p no:cacheprovider "$D"
```

The audit regrades 80 compressed JSON records, reproducing `scores.csv` and `jobs.json`. Every solver file contains the exact input specification, code hashes, policy, call summaries, internal event records, times, sizes and available reference radii. `peak`, `common` and `last` in the CSV are fractions. A missing score is unverified. `stopped` on a pilot denotes the event label, which may be a partial operation. `retained` counts the largest bond observed at accepted steps, `work` is the solver's recorded high-water rank and `bytes` is peak storage of a single accepted MPO. `scratch` is an internal estimate in bytes. Use process `rss` in MiB for memory comparisons. The observer costs are separate. Censored runs can overrun a short allowance by the last indivisible operation.

## Replaying individual jobs

The following example creates a new result inside ignored scratch space. Change the key to any ordinary job in `jobs.json`. Use a new output name for each rerun. For `repeats` run the 0, 1 and 2 pairs in baseline–tuned, tuned–baseline and baseline–tuned order. `timing` holds the separate cross-method repeats from the parent study. `logs/pA75`, `logs/pA714` and `logs/pB75` retain tuned calibration runs reused as full jobs. `cA75` is the earlier coarse miss. The `pilots/*.txt` files are exploratory observer traces, outside the solver ledger.

```sh
python3 -B - <<'PY'
import json, subprocess, sys
from transition_tdvp.interacting_scaling.ranked.audit import HERE, read
key = "logs/tuned-s7v0.5"
spec = json.loads((HERE / "jobs.json").read_text())[key]
study = read(HERE / (key + ".json.gz"))["study"]
module = "screen" if study == "screen" else "driver"
subprocess.run([sys.executable, "-Bu", "-m",
    "transition_tdvp.interacting_scaling.ranked." + module,
    "scratch/fresh/" + key, json.dumps(spec)], check=True)
PY
```

## Rebuilding the 17-site observer

Run this in a fresh disposable copy of the repository, with no prior scratch directory. It archives the previous scores in that copy and creates all needed MPOs and independent density targets from scratch. Keep the other archived results in place for the full audit. The solver and observer create new files exclusively. Wall times vary. If the local machine exceeds the prescribed limits, report a censored replay.

```sh
(
  set -e
  tmp=$(mktemp -d)
  git archive HEAD | tar -x -C "$tmp"
  cd "$tmp"
  mkdir -p "$D/scratch/original"
  mv "$D/logs/tuned-s17v0.5.json.gz" "$D/logs/tight-s17v0.5.json.gz" \
     "$D/signed.json.gz" "$D/phase.json" "$D/density_check.json" \
     "$D/density48.txt" "$D/scratch/original/"
  python3 -Bu -m "$d.converge" 17 0.5 0
  python3 -Bu -m "$d.converge" 17 0.5 1
  python3 -Bu -m "$d.density" 48 > "$D/density48.txt"
  python3 -Bu -m "$d.verify17" 48 signed
  python3 -Bu -m "$d.phase"
  python3 -Bu -m "$d.density" 48 --check
  python3 -Bu -m "$d.audit" --write
  python3 -Bu -m "$d.audit"
  python3 -Bu -m "$d.diagnostic"
  echo "$tmp"
)
```

The first `converge` writes 2,887 consecutive MPOs in `scratch/s17v0.5`. The second stores comparisons only. The first `density` writes 82 targets in `scratch/density48`, segment measurements to standard output and a supplementary resource log. The check run verifies these targets and records its own separate timings. `verify17` and `phase` provide the primary certificate inputs described in [the derivation](CERTIFICATE.md). `diagnostic` regenerates independent small-system tests, without participating in grading.
