# Replaying isolated Test A

[Design](PLAN.md) · [Results](README.md) · [Numerical calls](calls.jsonl.gz) · [Scores](scores.csv.gz) · [Summary](summary.json)

Use the repository root, [the pinned numerical environment](../../adaptive_support_bond_lift/README.md) and Python assertions. The original run used two separate processes per stage with one BLAS thread each. Each worker has a 2048 MiB watchdog. Concurrent totals can change with load. Do not compare them as alternating-process speed measurements.

## Verify this archive

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
out=$(mktemp -d)
export MPLCONFIGDIR="$out/mpl" XDG_CACHE_HOME="$out/cache"
D=transition_tdvp/predictor_drift_lift/isolated
d=transition_tdvp.predictor_drift_lift.isolated
shasum -a 256 -c "$D/sources.sha256"
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider "$D"
```

The [audit](audit.py) checks each input digest and frozen source, then rebuilds every score and summary from the archived physical checkpoint traces. It reuses the published per-call guard, locality checks and TT-SVD checks. Separate [observer identities](observer.py) verify the directional diagnostics in the six-site study. The observer code cannot feed an exact target to a solver.

## New executions

Use a disposable checkout with the same environment block and empty work directory above. Packing replaces this checkout's scores and records. Preserve the original first attempts. Workers resume from files saved at the end of each case.

```bash
for i in 0 1; do
  python3 -Bu -m "$d.baseline" "$out" "$i" 2 > "$out/base$i.log" 2>&1 &
done
wait
for stage in fixed auto; do
  extra=()
  if [ "$stage" = auto ]; then extra=(export export); fi
  for i in 0 1; do
    python3 -Bu -m "$d.campaign" "$out" "$stage" "$i" 2 "${extra[@]}" > "$out/$stage$i.log" 2>&1 &
  done
  wait
done
python3 -m "$d.audit" --pack "$out"
python3 -m "$d.audit"
python3 -m "$d.figure"
```

The auto-stage launcher appends two ignored arguments to match the recorded Python process layout. The [four unsuccessful preparations](exports.json) with zero or one such argument produced different bytes at the first input of each shard. The digest guard rejected them before calling a solver. With two extra arguments every submitted input matched. If a host cannot reconstruct a matching input, do not relax the guard.

The initial baseline workers only generate the 830 publication inputs. The fixed workers launch all fresh holdout comparators after freeze, then execute each of the four matched 6/6 lifts on the 84 difficult and transfer inputs. They also perform the offline target diagnostics. The final workers run fully adaptive joint calls on all 902 and the predictor-only and drift-only controls on the same 84. Published adaptive calls are already present for all inputs. Cold arms are run independently. All source digests are taken from the frozen comparison implementation. A digest mismatch during preparation stops the worker before it enters the solver. Byte-for-byte reconstruction can depend on LAPACK, BLAS, temporary memory layout and platform.

## Raw fields

- Each compressed JSON line includes its grid index, labels, rotation seed or null, input digest, observed input motion, flip overlap and marginals, window geometry and operator bond profiles. `calls` holds published adaptive and ranked first attempts. `fixed` and `auto` contain the named extra arms. The charged clock excludes independent preparation and the observer. `observer` includes the extra common-gauge predictions in the matched arm. `trace` stores signed distance at each physical exposure.
- `pre` and `numerical` measure the same gate on the true incoming principal root and the numerical MPO, respectively. `post` compares the normalized MPO after splitting to the true outgoing root. `training` measures the fitted action against its own target inside the exterior frame. `excess` is the exact-input pre-cut error minus the optimum on the selected window. `split`, `inherited`, `stored` and `work` give maximum new internal rank, untouched exterior bond, final bond and transient split rank.
- At 6/6, `gauge` records the exterior isometry check, exact-target polar and the target component discarded by projection into that exterior. `outside` is the norm of the true target outside the incoming and predicted column span, `missed` is the norm of true displacement there and `inside` is the in-span pre-cut error. `cosine` and `action_cosine` use real inner products with the true signed motion. The two complete predictor constructions are observed offline. The score table attaches these observer quantities to the corresponding cold arms only.
- `response` measures near-null response, condition on retained support, the ratio of largest to smallest nonzero Sylvester denominator, and the changes to the linear response before balancing when adding a relative denominator shift of `1e-8` or raising the relative eigenvalue threshold from `2e-14` to `2e-13`. These sensitivity checks do not modify the state.
- Summary triples are minimum, median and maximum. `paired` compares joint to published adaptive. The fixed low-loss subset is defined at four sites. The transfer subset is chosen by the registered six-site optimum, motion and overlap independently of measured action, training or solver success. A budget stop cannot contribute a pass.
