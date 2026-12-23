# Adaptive local unitary lift

[Results and limitations](REPORT.md) · [Initial plan](PLAN.md) · [Second freeze](REVISION.md) · [Solver](local.py) · [Audit](audit.py)

The reviewed branch `research/rank-controlled-siip` resolved to `207591a1bc8339f9ba1346a53b7e9dfcaa934968` when fetched. This study starts there. A clean independent full-history worktree at that SHA supplied the ranked comparator. Its [archived benchmarks](../rank_controlled_siip/README.md) passed their frozen checksums, 210 regression tests and ranked audit before new comparisons. All plotted measurements here are fresh. The combined suite passed 250 tests. Hardware was an Apple M2 running arm64 macOS 26.5.1. Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2 match the [earlier environment](../scaling_adaptive_siip/environment.json). Use double precision, one BLAS thread, a full Git checkout and a 2,048 MiB process limit as in the monitored drivers. Run commands from the repository root.

## Data and implementation

* Import `Adaptive, Policy` from `transition_tdvp.adaptive_local_lift.local` for the final default. `Adaptive(n)` starts at the vacuum. `update(j, d, channel)` takes the start, physical support length and a function `channel(rho, off)` acting in a queried marginal whose first site is `off`. `coherent(j, d, U)` applies the paired gate. The [first solver](solver.py) contains the common kernels. The [revision](refined.py) adds a local mixedness decision. [Frozen files](frozen.sha256) and [revision hashes](revision.sha256) include the policy and dependencies.
* [Standalone runs](jobs.csv) give every command parameter. `connected` denotes V1, `replay` denotes V2. Within either driver `new` selects its adaptive policy and `w-r-cap` invokes the original lift. In the reviewed ranked driver `new` selects ranked S-II-P. [Comparator verification](ranked_runs/README.md) checks file digests, Git blobs and the numerical policy. Seeds 829617 and 1031837 belong to the first and second rotated tests respectively.
* [Runs](runs.csv) and [physical clocks](clocks.csv) include failed attempts. `grid` contains fixed, global and V1 trajectories, `sweep` the common early grid, `early` the nine-site controls, `hold` and `second` the rotated cases, `final` the V2 grid, `ablate` and `extra` sensitivity checks. [Pairs](pairs.csv) distinguish the lift-only blocks from `series` with ranked. The [original published settings](original.csv) use the historical driver and [separate records](data/original/). [Two interruptions](data/interruptions.csv) have only partial stdout timings. No pass is assigned to them.
* [Raw spin runs](data/) store gzipped JSON with parameters, policy, timing, every channel and completed layer. For a dissipative adaptive event inspect `meta.queries` for each candidate and trigger. Compare the chosen left edge, width and `chosen_r` with each proposal. `meta.r` bills the union. A query can be rejected even when it supplied the widest fit. `cut` is squared discarded norm, `displacement` includes normalization. `rank` in the run table is a spatial bond, `gate_rank` the selected compact polar dimension. `max_rank` in the adaptive clock table includes trial rotations. Depth is the longest chain of overlapping accepted gates. Per-state bills on a B copy include its parent A, excluding earlier independent B copies.
* All errors in tables are fractions. `upper` in the clock table grades the endpoint, `prefix_peak` the current step or layer including its endpoint, `A_peak` all spin steps so far, `standalone_peak` those steps and the present layer, `through_upper` the whole history. `A` is cumulative, `B` incremental, `standalone` charges A plus that B and `total` includes all B so far. Run totals include partial work. Observers are separate. RSS is process high water including any interleaved observation. Timers charge computation after interpreter imports. Failed bounds, missing layers and time stops never certify completion. The [late refinement](data/refinement.csv) and [stronger final bound](data/weighted27.csv) supplement the original endpoint records without rewriting them.
* [Independent ranked runs](ranked_runs/README.md), [bridges](bridges/README.md) and [transfers](transfers/README.md) have their own data, scoring conventions and replay instructions. The transfer names `old`, `new` and `revised` denote original, V1 and V2. Supplementary probes remain separate.

## Verify the distributed results

`audit` grades saved distances, margins, call order, physical coverage, fit locality, identities and paired timings. It rebuilds the tables. Full tensor trajectories require fresh replay. Use assertions throughout. Exact costs, timeout positions and floating-point ranks can vary on other hosts. The audit checks the distributed inventory and its performance criterion.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/adaptive_local_lift
d=transition_tdvp.adaptive_local_lift
shasum -a 256 -c "$D/frozen.sha256"
shasum -a 256 -c "$D/revision.sha256"
python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip "$D"
python3 -m "$d.audit"
python3 -m "$d.figures"
```

## Repeat the spin experiments

Use a disposable checkout with the environment above. Keep an independent, clean full-history comparator. This first block verifies the reviewed archive separately.

```sh
work=$(mktemp -d)
BASE="$work/reviewed"
git clone --quiet --no-checkout . "$BASE"
git -C "$BASE" checkout --quiet --detach 207591a1bc8339f9ba1346a53b7e9dfcaa934968
(
    cd "$BASE"
    shasum -a 256 -c transition_tdvp/rank_controlled_siip/frozen.sha256
    python3 -m pytest -q -p no:cacheprovider transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip transition_tdvp/rank_controlled_siip
    python3 -m transition_tdvp.rank_controlled_siip.audit
    git status --short
)
```

The complete block replays the main spin study. The move preserves the distributed data and leaves empty destinations for new runs. `batch --list` prints the exact 133 individual invocations, and `batch --list final` restricts the list to one group. The following replay is sequential. The original campaign overlapped independent processes.

```sh
mv "$D/data" "$work/original"
mkdir -p "$D/data/calibration"
python3 -Bu -m "$d.batch" --list
python3 -Bu -m "$d.original" diagnostic
python3 -Bu -m "$d.original" 0
python3 -Bu -m "$d.original" 0.5
python3 -Bu -m "$d.pilot" > "$D/data/calibration/simple.log"
python3 -Bu -m "$d.batch"
python3 -Bu -m "$d.pairs"
python3 -Bu "$D/matched.py" "$BASE"
python3 -Bu -m "$d.natural"
python3 -Bu -m "$d.profile"
python3 -Bu -m "$d.late"
python3 -Bu -m "$d.strong" 24
python3 -Bu -m "$d.strong" 27
python3 -Bu -m "$d.recovery"
python3 -m "$d.audit"
python3 -m "$d.figures"
```

To reproduce only the headline series in a separate disposable checkout, leave the distributed records in place except for `mv "$D/data/series" "$work/first-series"`, then run `python3 -Bu "$D/matched.py" "$BASE"` and `python3 -m "$d.audit"`. To attempt the two interrupted runs, use `python3 -Bu -m "$d.connected" 65 0 new --group grid` and `python3 -Bu -m "$d.replay" 65 0 new --group final` separately. The SVD exception depends on LAPACK. The supplementary `recovery` command retries a finite failed SVD with `gesvd` and retains the original deadline.

To reproduce the remaining studies use the [ranked commands](ranked_runs/README.md#reproduce), [bridge commands](bridges/README.md#reproduction) including the [second freeze](bridges/README.md#second-freeze), and [transfer commands](transfers/README.md#reproduction) in separate disposable copies. These include the independent observers, historical and diagnostic runs and ancillary plots.
