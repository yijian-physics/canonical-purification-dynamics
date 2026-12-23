# Replaying the connected branches

Run at the repository root with the [pinned environment](../../cmi_loss_complexity/README.md), Python assertions on and one BLAS thread per process. The following commands audit the archived records and rebuild the tables and figure.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
work=$(mktemp -d)
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache"
m=transition_tdvp.adaptive_support_bond_lift.trajectory
D=transition_tdvp/adaptive_support_bond_lift/trajectory
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$m.analysis"
```

For a fresh run, continue in that shell. Jobs are individually resumable with the same scratch directory and compatible digests. Keep the scratch checkpoint archive until the last stage has finished. The distributed logs contain tensor digests and the complete observations, with tensor contents reproducible through these commands.

```sh
python3 -Bu -m "$m.campaign" base "$work/raw" --out "$work/data"
python3 -m "$m.audit" --data "$work/data" --base
python3 -Bu -m "$m.campaign" joint "$work/raw" --out "$work/data"
python3 -Bu -m "$m.campaign" controls "$work/raw" --out "$work/data"
python3 -m "$m.analysis" --data "$work/data"
```

## Records

- The [protocol](PLAN.md) fixes the 184 labels and the 15-branch subset. Each [gzip JSON job](data/) names one spin case by zero-based index in `CASES`, the producer and the probe method. An `own` job evolves A once, saves a checkpoint at each anchor, and branches each B independently. A lift continues with warm history for P. The `cold` job resets history for that producer's P. A different consumer also starts cold. Ranked has no correction memory.
- [Scores](scores.csv.gz) give one row per path with guarded `peak` and `A_peak`, `B_peak`, `P_peak`. Unguarded final distances and `incremental` refer to the final checkpoint. `inc_peak` includes all accepted probe subexposures and the guard. `common_peak` restricts the comparison to shared spin anchors, completed bath channels, the layer endpoint and the final probe. The primary pass uses all checkpoints, including the lift's split factors against their exact split targets and each spin step against the continuous target. A loss is confirmed if the observed error minus the guard is at least .01. The intervening uncertainty band is inconclusive.
- For a lift gate, `actual` is the error of its accepted unitary on the exact input. `before_cut` and `error` use the numerical input and cover inherited drift. `pre_incremental` and `incremental` compare to the principal root obtained by applying the physical channel to the numerical $YY^\dagger$. `displacement` isolates TT-SVD and renormalization. Exact labels `loss4`, `best4`, `loss6` and `best6` refer to the geometry at the corresponding attempted width wherever proper. `loss` and `best` use the selected width. All these diagnostics are computed after the solver returns.
- For new lift arms `meta.trials` records every proposal and its charge. The flat `queries` include narrower fitting regions within proposals. `r` records the fresh union while `picked` gives the chosen fit size. `meta.cuts` reports every new split. `split_rank` excludes inherited bonds, `exterior_rank` includes the two exterior interfaces, `bond` is the stored maximum and `work_rank` is the recorded temporary maximum. Ranked work refers to solver call reports. Strict whole-state filters count the actual unmodified input and all accepted stored checkpoints. They do not constrain temporary ranks.
- [Costs](totals.csv) sum each shared spin once and every separate bath and probe. `standalone` in the scores charges an entire path, so summing those values double counts preparations. Observation times are separate. Wall time excludes process startup and final serialization. RSS in MiB includes observation. Single-run timings were taken under varying system load.
- [Audit](audit.py) reconstructs the order, producer identities, target invariants, costs, gate geometry, causal memory, guard decisions, counts and paired regressions from raw records. The complete-data audit fails closed if a spin, bath or process stop leaves missing observations. Replays should retain all stops in the denominator. Baseline diagnostics compare the 920 ranked/current records to the previous [revised run](../../context_corrected_lift/trajectory/revision/scores.csv.gz).
- The first ranked job carries the pre-fix driver digest. The original adapter incorrectly bound `create` as a mock option before the first lift invocation. The corrected adapter installs the factory explicitly. `first_driver()` reconstructs the original source hash, accepted only on that first ranked job. The ranked result was retained.
