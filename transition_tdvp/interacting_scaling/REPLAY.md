# Reproducing the interacting study

Use the repository root on `research/interacting-lift-siip-scaling`. The base is `c8ff45db81a8631198c339e37548b2a58a13e7e2`. See [environment](environment.json) for the measured Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2 on macOS arm64. Use assertions. The timing pairs alternate fresh workers on one machine. Wall clocks reflect other activity on the host. Use one BLAS thread per process. Large output snapshots belong in the ignored scratch directory.

## Check the archive

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$(mktemp -d)" XDG_CACHE_HOME="$(mktemp -d)"
D=transition_tdvp/interacting_scaling
d=transition_tdvp.interacting_scaling
shasum -a 256 -c "$D/distribution.sha256" > "$MPLCONFIGDIR/verified"
python3 -m transition_tdvp.causal_sweep_lift.audit
python3 -m "$d.audit"
python3 -m "$d.ranked.audit"
python3 -m "$d.physical.audit" --blind
python3 -m "$d.physical.bare"
python3 -m "$d.probes.audit"
python3 -m "$d.regression.audit"
python3 -m "$d.recheck"
python3 -m pytest -q -p no:cacheprovider \
  transition_tdvp/loss_siip transition_tdvp/compact_siip \
  transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip \
  transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip \
  transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity \
  transition_tdvp/context_corrected_lift transition_tdvp/adaptive_support_bond_lift \
  transition_tdvp/predictor_drift_lift transition_tdvp/causal_sweep_lift "$D"
```

The archive contains 111 lift trajectories including diagnostic repeats and a separate 17-site enclosure, 80 ranked attempts and three additional long runs, 41 physical jobs in the principal loss audit, separate bare bounds, 69 probe jobs and 24 transfers. A zero in a time series refers to a measured zero. Empty grade fields mean unavailable. A partially observed pilot can have a prefix peak and still have an incomplete status. `last` in the lift ledger is the layer label, which can be partial. `passed_to` is the last completed checked layer before a miss. `first` is a one-based operation number. Site indices and per-layer indices are zero-based. In B a continued diagnostic can have a later endpoint after the first miss. The full trajectory still fails. Signed errors in CSV and JSON are fractions. Times are seconds, RSS in MiB, storage counters in bytes. Each full job has 180 solver seconds, 420 observer seconds and a 2 GiB watchdog. Pilots have their own lower allowances. The final indivisible operation can overrun a clock.

## Rebuild both 17-site calculations

The following subshell uses a fresh export. It replays both solvers, generates the density independently, rechecks every sign witness, and compares the entire graded sequences to the archive. The original study used a clean index export with these same source files. A fresh run may have slightly different floating-point results. The comparator checks an absolute repeat tolerance of $10^{-8}$ as well as the strict original threshold. The separate archived fingerprint check requires the exact recorded arrays. Time and memory counters can change.

```sh
(
  set -eu
  original="$PWD/$D"
  scratch=$(mktemp -d)
  mkdir "$scratch/old" "$scratch/new"
  git archive HEAD | tar -x -C "$scratch/new"
  cd "$scratch/new"
  R="$D/ranked"
  mv "$R/logs/tuned-s17v0.5.json.gz" "$R/density48.txt" "$R/signed.json.gz" \
     "$D/cert/main.json.gz" "$scratch/old/"
  mv "$D/cert/phase.json" "$scratch/old/liftphase.json"
  mv "$R/phase.json" "$scratch/old/rankedphase.json"
  python3 -Bu -m "$d.ranked.converge" 17 0.5 0
  python3 -Bu -m "$d.ranked.density" 48 > "$R/density48.txt"
  python3 -Bu -m "$d.ranked.verify17" 48 signed
  python3 -Bu -m "$d.ranked.phase"
  python3 -Bu -m "$d.cert.run" main
  python3 -Bu -m "$d.cert.phase"
  python3 -B -m "$d.recheck" "$original"
  mv "$D/compare-new.json.gz" "$scratch/old/"
  python3 -Bu -m "$d.compare" new
  echo "$scratch"
)
```

The 17-site ranking audit also cross-checks the separate density repeat saved in `ranked/density_check.json`. See [ranked replay](ranked/REPLAY.md) to regenerate that second consistency run, tighter solver and diagnostics. The two observers can run concurrently after the common reference is available. Each charges the full measured reference time. The nominal density charge is rounded up to centiseconds for the lift. The sign replay of the lift includes its repeated solver work in the observation clock. `check17 17 .5 4 48` and `cert.score` are the exploratory block and compression pilots, invoked with `python3 -m "$d.check17" 17 .5 4 48` and `python3 -m "$d.cert.score"`. These pilots are excluded from the grade.

## Repeat other jobs

For an independent single lift check that writes no tracked files, run the following. Replace the key with a name from [jobs.json](jobs.json). The equality check applies to complete runs on comparable platforms.

```sh
python3 -B - <<'PY'
import json, threading
from transition_tdvp.interacting_scaling import harness as h, audit as a
threading.Thread(target=h.m.watchdog, daemon=True).start()
key = "mid7v0.5"
spec = json.loads((h.HERE/"jobs.json").read_text())[key]
result = h.run(**spec)
old = a.load(h.HERE/"lift"/(key+".json.gz"))
assert result["status"] == old["status"] == "complete"
assert abs(result["peak"]-old["peak"]) < 1.e-8
print(result["peak"], result["wall"], result["observer"])
PY
```

For the full lift inventory, the three cross-method pairs, and the extra ranked scale ladder, use a disposable export. Runners skip or refuse existing outputs. When resuming, keep the directory and repeat only missing jobs. The SVD failure on `trial7` can depend on the numerical libraries. No new run overwrites the first attempts in the source checkout.

```sh
(
  set -eu
  scratch=$(mktemp -d)
  mkdir "$scratch/new"
  git archive HEAD | tar -x -C "$scratch/new"
  cd "$scratch/new"
  mv "$D/lift" "$D/long" "$D/ranked/timing" "$scratch/"
  mkdir "$D/lift" "$D/long" "$D/ranked/timing"
  python3 -Bu -m "$d.pairs"
  python3 -B - <<'PY'
import json, subprocess, sys
from transition_tdvp.interacting_scaling.harness import HERE
pkg = "transition_tdvp.interacting_scaling"
for key,spec in json.loads((HERE/"jobs.json").read_text()).items():
    if not key.startswith("pair"):
        subprocess.run([sys.executable,"-Bu","-m",pkg+".harness",key,json.dumps(spec)],check=True)
for n in (25,33,65):
    spec=dict(n=n,v=.5,arm="tuned",limit=180)
    subprocess.run([sys.executable,"-Bu","-m",pkg+".ranked.screen",
                    "../long/n"+str(n),json.dumps(spec)],check=True)
PY
  echo "$scratch"
)
```

For the other measurements use the detailed commands in [physical loss](physical/README.md#replay), [ranked](ranked/REPLAY.md), [probes](probes/README.md#verification-and-replay) and [regressions](regression/README.md#replay). Use independent disposable copies for the measurement campaigns. The [original baseline audit](../causal_sweep_lift/audit.py) covers the earlier isolated, connected and scrambled inventories. Regrading an old inventory is separate from rerunning the matched controls in this directory.

## Regenerate tables and plots

Run this in an unmodified disposable copy to rebuild the measured tables and figures from the archives. The scripts also validate the specific published outcomes. A changed budget stop or rejected pilot can invalidate an assertion on a different machine. Investigate the first changed row before interpreting the replay.

```sh
python3 -m "$d.ranked.audit" --write
python3 -m "$d.audit" --write
python3 -m "$d.physical.audit" --blind --write
python3 -m "$d.physical.bare"
python3 -m "$d.probes.audit" --write
python3 -m "$d.regression.audit" --write
python3 -m "$d.figures"
python3 -m "$d.physical.figures"
python3 -m "$d.probes.plots"
```

The [plan](plan.sha256), [screen](screen.sha256), [locked controller](frozen.sha256), [ranked settings](ranked/frozen.sha256) and [individual exposure trial](probes/trial.sha256) have distinct hashes. [Distribution checksums](distribution.sha256) include all tracked files in this study except the manifest itself. Scratch snapshots, temporary caches and absolute host paths are excluded.
