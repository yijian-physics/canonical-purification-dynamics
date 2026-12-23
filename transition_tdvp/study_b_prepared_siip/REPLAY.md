# Reproducing Study B

Run from the repository root with assertions enabled. The [machine record](environment.json) gives Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1 on macOS arm64. The plots and tests used Matplotlib 3.9.4 and pytest 8.4.2. The reviewed upstream branch was still at `ee5401bcbf9d4f36b79863ef20a4dcef75748f30` before work began. All changes are in this subtree.

## Audit without the offline tensors

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
export MPLCONFIGDIR="$tmp/mpl" XDG_CACHE_HOME="$tmp/cache"
D=transition_tdvp/study_b_prepared_siip
d=transition_tdvp.study_b_prepared_siip
i=transition_tdvp.interacting_scaling
shasum -a 256 -c "$D/distribution.sha256" > "$tmp/checked"
python3 -m "$d.bank.audit" --holdout
for a in "$d.large.audit" "$d.controls.audit" "$d.block.audit" "$d.enrich.audit" "$d.audit"
do
    python3 -m "$a"
done
for a in transition_tdvp.causal_sweep_lift.audit "$i.audit" "$i.ranked.audit" \
         "$i.probes.audit" "$i.regression.audit" "$i.physical.bare" "$i.recheck"
do
    python3 -m "$a"
done
python3 -m "$i.physical.audit" --blind
python3 -m pytest -q -p no:cacheprovider \
    transition_tdvp/loss_siip transition_tdvp/compact_siip \
    transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip \
    transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip \
    transition_tdvp/adaptive_local_lift transition_tdvp/cmi_loss_complexity \
    transition_tdvp/context_corrected_lift transition_tdvp/adaptive_support_bond_lift \
    transition_tdvp/predictor_drift_lift transition_tdvp/causal_sweep_lift \
    transition_tdvp/interacting_scaling "$D"
```

In a disposable copy, `python3 -m "$d.audit" --write` regenerates all parent tables from the compressed jobs. Then `python3 -m "$d.figures"` renders both figures. A plotting stack change may change PNG bytes.

## Freshly rebuild and compare the nine-site results

```sh
export PREPARED_BANK="$tmp/small"
python3 -Bu -m "$d.bank.build" i9v1.4t0.85 s9v0.5 l9v0.5k6
python3 -Bu -m "$d.replay" --verify --output "$tmp/first" \
    main/s9v0.5-projected main/i9v1.4t0.85-projected main/l9v0.5k6-projected \
    base/s9v0.5-stock base/i9v1.4t0.85-relaxed base/l9v0.5k6-tuned
python3 -Bu -m "$d.bank.build"
python3 -Bu -m "$d.bank.build" --holdout
python3 -Bu -m "$d.replay" --group paired --verify --output "$tmp/alternating"
```

[Small input details](bank/README.md) cover the physical scan, independent verification and 27 archived sets of exact core bytes. Other regenerated MPOs may differ by a virtual gauge. All comparisons within one campaign must share one frozen bank. `--verify` enforces identical input hash, accepted prefix sequence, physical pass and maximum change below $10^{-8}$ in signed distances. Use it only for reproduced passes on the archived inputs. The full [job inventory](jobs.json) gives identifier, backend, parameters and limits. An output directory is optional and existing jobs are never overwritten.

## Large cases

Set `PREPARED_LARGE` to the supplied scratch bank if available. Otherwise use the [large-bank rebuild](large/README.md) in a disposable tree. That recipe creates new tensors, export manifests and witnesses together. Reset `D` and `d` to the parent names above in the same tree. Newly compressed physical roots can differ slightly after SVD. Use their own physical grade and compare results at the stated precision. Never combine old witness hashes with new tensors. The raw driver labels the 17-site jobs `unverified` until [audit.signed](audit.py) adds the independent sector radii. The replay prints the physical grade separately.

```sh
python3 -m "$d.large.audit" --inputs
python3 -Bu -m "$d.replay" --output "$tmp/large-jobs" \
    main/bigs17v0.5k6-projected third/bigl17v0.5k6-projected \
    main/bigl15v0.5k6-projected cap64/bigl13v1.4k6-projected
```

On the original frozen inputs add `--verify` to that command. For the full numerical campaign use a fresh output folder. The archived initial and paired orders have separate purposes. Only the paired group is ordered for timing comparisons. All workers are cold, one process per job. Spin evolution, bank serialization, shared input loading and independent observations are separate from solver comparisons. No cross-worker amortized timings are claimed.

```sh
for group in base pilot lean ranks proto two open main blind variants budget48 budget54 cap40 cap64 third twin paired
do
    python3 -Bu -m "$d.replay" --group "$group" --output "$tmp/reruns"
done
```

For the additional cold experiments see [block](block/README.md), [residual enrichment](enrich/README.md) and [bridge and exterior diagnostics](controls/README.md). To repeat the largest join with the supplied bank and its matching input manifests, use

```sh
for arm in stock new-off
do
    python3 -m "$d.controls.halves" worker 17 "$arm" "$tmp/bridge-$arm.json"
done
```

## Reading the evidence

- [scores.csv](scores.csv) has 470 cold single-chain jobs, including 424 passes, 20 source-workspace stops, 15 confirmed misses, four inconclusive partial layers, four timeouts and three convergence-only completions. A timeout can have an input-only peak. The principal grade is `status`. `original` is the provisional worker label. `first_miss_j` marks the first failed upper-bound check. `stopped_j` is the last attempted zero-based map position on a nonpass.
- [maps.csv](maps.csv) has 1,117 attempted calls. [Compressed raw records](runs/) include 1,841 input or accepted state checks, correction details, backend and fallback logs. Scores and reference radii are fractions, time in seconds, peak RSS in MiB and scratch and cache counters in bytes. The cache and scratch columns are kernel estimates. `action_s` is nested in `solve_s`. Some older summaries lack a subcounter, shown as zero or blank. Whole-call timing includes those costs. Early calibration logs predate per-prefix output hashes. The final driver checks the initial and preceding tensors around every call.
- [matched.csv](matched.csv) compares the best available passing reference per initial task. Blank ratios indicate missing passes. [paired.csv](paired.csv) contains all 15 alternating comparisons. Prior arms cover every seven-site clock, the nine-site crossing and both nearest $.5$ neighbors, isolated probes and five larger feasibility cases. Holdout comparisons use trial and tuned. No speed ratios use incomplete or extrapolated results.
- The [input ledger](bank/index.json), [large-state ledger](large/states.csv) and [larger losses](large/loss.csv) are independent of solver performance. Map-level lower bounds refer to each finite physical channel. Per-job loss columns are maxima over attempted maps, which can occur at different positions.
- [Clean replay log](recheck.txt) covers the main endpoints from detached code revision `57be9f9`. The small cases regenerated the inputs. The larger tests reused the hash-verified prepared bank. Wall times in this check are single repetitions and are excluded from speedup estimates.
