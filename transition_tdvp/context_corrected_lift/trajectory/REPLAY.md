# Replaying connected branches

The [plan](PLAN.md) uses the published 184 spin, bath and probe branch labels. [Campaign](campaign.py) takes the ranked spin and bath implementations and `rank_channel` directly from the [pinned driver](../../cmi_loss_complexity/trajectory/campaign.py). They invoke `ranked.evolve` and `ranked.expose` with the original default policy. V2 calls `local.Adaptive` without policy overrides. The three interventions run `Context`. Their numerical state and bounded history are forked independently at each spin clock. No bath or probe output is reused to generate another branch.

The first six trajectories use $N=5,7$, $V=0,.5,4$, spin clocks $.001,.01,.2,.5,1,2$ and $p=0,.05,.3,.5,1-e^{-t}$. Two more trajectories use $(N,V,t)=(5,32,1/32)$ and $(7,64,1/64)$ with $p=0,.5$. Every probe acts at sites $N//2-1,N//2$ with exposure $1/8$. The split lift uses ceiling .05 and the same anchor intervals for every arm. The spin observer checks every split factor against the exact split history and every complete step against the independent continuous density root. Ranked uses its continuous generator, so each accepted clock gets the continuous reference. Bath references begin anew at the exact continuous spin endpoint. Ranked approximates exact half mixing at exposure nine and is judged against the exact half-mixture. For $p>.5$ both methods perform a conjugation and a complementary mixture. Ranked conjugates last and the lift first. The audit checks their common physical endpoints. Probe references always use the intended preparation, with a separate score against $\sqrt{\Phi(YY^\dagger)}$ of the submitted checkpoint. No sign choice, projection or replacement enters the solver.

## Records

- [Raw jobs](data/) are gzip JSON. Each own job records a single `A` list, then `branches` with separate bath `B` lists and probes `P`. Each physical prefix retains the signed post-cut error. At dissipative gates `loss4` and `best4` use the fixed four-site partition. Unsuffixed values use the selected partition. `queries` includes proposals and rejected fits, and `feedback` records corrections, rejections, resets and reach. `r` is the fresh query union. `hi - lo` is its cumulative span through memory. `age` counts retained consecutive update links. The new memory is a signed density discrepancy on a previous active window. It can carry influence from a larger region than the current fresh query. The final output of a composed local unitary gets one split. Its factors are individually checked. No extra physical checkpoint separates two factors of this same gate.
- `refit` is the original marginal rule fitted on the exact physical input at the selected context. `actual` tests the numerical gate on the true incoming root. `before_cut` uses the numerical input against the intended target and `error` scores the submitted output. For V2 the span comes from its actual gate. For new fits, the observer reconstructs the original rule on the same selected support and context with the numerical input density. The resulting control has `v2_training` and `v2_error`. `outside` is true input mass in Frobenius norm outside that training span, `missed` the corresponding displacement, `inside` and `outside_err` the two components of the actual gate's error. A new fit can act across the old span. The reconstruction is an observer comparison without trajectory credit.
- [Scores](scores.csv.gz) retain all branches, including transferred and cold probes. `method=own` alone contributes to coverage. `first` is the first stage to miss, `index` the zero-based row within that stage. `flag` gives evidence present at that first miss, in order of exact split discrepancy, intrinsic support limit, large exact-input gate error, a threshold crossing at truncation, or remaining history and mixed effects. These are diagnostics. Several mechanisms may contribute together. `A_peak` includes both split factors and continuous comparisons for the lift. `A_cont_peak` isolates the latter. `P_final` and `incremental` are raw endpoint errors. Peak fields other than `split_peak` include the guard. `max_loss4` and `max_loss` are largest per-factor losses along the scored lift branch at fixed and selected widths. Continuous ranked evolution has no such factorization. A common bound on each loss does not bound their sum.
- [Totals](totals.csv) charge shared spin work once per own run and all separate layers and probes. Swap jobs charge the new probe only. `standalone` in scores combines spin through the requested clock with one layer and one probe, even for a swap. Jobs run with other system load. These times are descriptive. `rss` in MiB is a process high-water mark including observation. `stored` and `work` are maxima in the reported prefix logs. Ranked working rank is reported at the final row of each call. Gate depth is recomputed in sequence order from active intervals, fusing a correction on its own gate. Numerical times include copies, setup and compression. Reference construction, diagnostics and serialization are separate.
- [Decision](decision.json) counts changes from V2 to combined on complete matched physical histories. Only [the parent decision](../PLAN.md) governs publication.

## Commands

Run from the repository root with the [parent environment](../PLAN.md), assertions enabled and the Python versions in the [pinned README](../../cmi_loss_complexity/README.md).

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
work=$(mktemp -d)
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache"
m=transition_tdvp.context_corrected_lift.trajectory
D=transition_tdvp/context_corrected_lift/trajectory
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$m.audit"
python3 -m "$m.analysis"
```

To regenerate the data in a fresh directory use the same shell environment. The first command runs only original arms and their shared probes. The second campaign command fills in the new jobs. A complete gzip JSON job is resumable with its cache of tensor checkpoints intact. Delete neither during a replay.

```sh
python3 -Bu -m "$m.campaign" "$work/raw" --out "$work/data" --base
python3 -m "$m.audit" --data "$work/data" --base
python3 -Bu -m "$m.campaign" "$work/raw" --out "$work/data"
python3 -m "$m.audit" --data "$work/data"
python3 -m "$m.analysis" --root "$work"
```

The audit reconstructs marker order, clocks, budget use, guarded scores, classifications and regression pairs from the raw logs. It checks policy identities, digest equality, locality, unitary defects, span identities and causal feedback age and reach. It expects all distributed jobs to complete. A stopped rerun cannot pass this coverage audit. Full tensor comparisons require fresh replay.
## Second feedback and diagnostics

The [second protocol](../REVISION.md) changes history feedback only. [Revision launcher](revision.py) repeats the two history-enabled arms and the five additional transfer jobs involving the combined rule for each spin case. The launcher's child process installs the new controller factory and source identity, keeping the original campaign's timing boundaries. Its audit reads the remaining unchanged jobs from the original data directory. All first-freeze scores stay available.

For the distributed files, add the following commands to the verification sequence.

```sh
python3 -m "$m.diagnostics"
python3 -m "$m.revision"
python3 -m "$m.analysis" --root "$D/revision"
python3 -m "$m.diagnostics" --data "$D/revision/data" --initial "$D/data"
```

For a new second run, retain the first replay's scratch directory. Revised checkpoints get a separate subdirectory. These commands never update the distributed data.

```sh
python3 -m "$m.diagnostics" --data "$work/data"
python3 -Bu -m "$m.revision" "$work/raw" --out "$work/revision/data"
python3 -m "$m.revision" --out "$work/revision/data" --original "$work/data"
python3 -m "$m.analysis" --root "$work/revision"
python3 -m "$m.diagnostics" --data "$work/revision/data" --initial "$work/data"
```

[Diagnostics](diagnostics.py) count each spin history once, plus each bath branch and probe. Corrected and uncorrected variants each have 1,270 spin mixtures, 365 bath mixtures and 184 probes. Gate labels use the actual numerical unitary on the independent true input with the guard, before truncation. The AUC is the probability that a missed gate has a larger signal than a successful gate, giving ties half weight. Signals come from the selected proposal prior to any correction. `max_gap` uses all queried contexts. The threshold .002 is the published local policy scale, applied descriptively to each scalar. These pooled comparisons share prefixes and vary with the update type. They are descriptive checks without any selection by the solver. `corrections.csv` reports the actual number of attempts, applied corrections, storage and numerical cost. A reset includes a cold first update.
