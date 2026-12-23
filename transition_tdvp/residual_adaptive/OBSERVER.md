# Independent observers and controls

[Reference table](data/cmi.csv) · [Matched boundaries](data/observe_groups.csv) · [Validation record](data/observe_checks.json) · [Reference methods](../adaptive_bond_scaling/METHODS.md)

All 35 schedules in the two frozen plans have complete reference coverage. Thirty driven histories contain 3,650 events. Four shorter schedules use exact prefixes of those histories. The remaining schedule is a held-out seven-spin test. Reference coverage and solver completion are separate.

## Reference construction

The [physical observer](../adaptive_bond_scaling/reference.py) evolves the density, computes the principal root from its spectrum and propagates a second root by kicks alone. For each event $i$, `omitted` is the Frobenius distance between those roots. At 9 and 11 spins the physical evolution keeps all reachable even spin words. Larger cases use the existing [independent-block observer](../adaptive_bond_scaling/clusters.py) at zero coupling and [checked Bell sectors](../adaptive_bond_scaling/thirteen.py) at 13 interacting spins. The latter stores temporary complex64 roots with a measured cast error. These decompositions are confined to validation. The root allowance of $2\times10^{-7}$ and CMI allowances of $10^{-10}$ or $10^{-9}$ are empirical.

[Reference files](data/refs) preserve the earlier schema. Checks against the corresponding archived files cover 3,100 shared events. The largest absolute discrepancy in omission or any standard-width loss was $3.56\times10^{-15}$ or less. A shorter run selects the first requested events after checking the schedule, so the last event of a 75-sweep prefix is bath 300, before the next kick.

## CMI and support

For a bath at anchor $j$, take $A=\{j,j+2\}$, $B=W\setminus A$ and $C$ outside the contiguous lift window $W$. The bath fixes both marginals on $B$ and $BC$. With $\Delta$ denoting post minus pre, its loss in nats is

$$
L_W = I_{\rm pre}(A:C\mid B)-I_{\rm post}(A:C\mid B)
=\Delta S(ABC)-\Delta S(W).
$$

[observe.py](observe.py) replays the density, sums over equal exterior bits and diagonalizes both parity blocks of each marginal. The [observable files](data/observe) include every covering window from width 3 through the full chain at 9 and 11 spins. For larger sizes they include the archived boundary-clamped windows of widths 3 through 6. The standard left edge is $\min(N-w,\max(0,j-\lfloor(w-3)/2\rfloor))$. The key `left,width` uses zero-based sites. Row 0 holds the input. Event $i$ has row $i$ here and row $i-1$ in the reference files. A skipped fit has no window.

Recomputed standard losses agreed within $3.56\times10^{-15}$. An independent test checks three off-center or enlarged windows against all four physical entropies on a complex random density. Kicks use signed pre-minus-post CMI on the fixed pair anchored at $\lfloor N/2\rfloor-1$ with the standard windows. The bath cancellation formula does not apply to kicks.

## Reading the tables

In [cmi.csv](data/cmi.csv), `case,D,n,v,p` identify the schedule, sweeps, spins, coupling and elementary probability. The transfer coupling is blank. `status` is reference completeness. `requested` counts required events and `events,baths,kicks` give measured counts. `group_size` is the largest consecutive same-site bath count and `groups` includes each kick separately. Only the split channels have groups longer than one. `omitted,omit_radius,z_signal` are endpoint diagnostics. Incomplete schedules leave those fields and `small` blank.

For each width $w=4,6$, `max_Lw` is the peak elementary bath loss. `max_group_Lw` is the peak pre-to-post loss of a complete bath group at one fixed partition. `large_sweepsw` lists one-based sweeps with at least one elementary loss $\ge 0.1$, separated by spaces. A blank list means none. `kick_minw,kick_maxw` are extrema over kicks alone. `small` requires every elementary bath loss plus its numerical allowance to be at most $10^{-4}$ at both widths.

At 75 sweeps with $p=0.5$, the large-loss sweeps at widths 4 and 6 are respectively 1–5 and 1–4 for $V=0$, and 1–4 and $\{1,2,4\}$ for $V=0.5$. At $p=7.5\times10^{-6}$ both schedules meet the small-loss criterion, yet omission reaches 1.525% and 1.329%.

[observe_groups.csv](data/observe_groups.csv) pairs each merged output with the inclusive range of original split outputs, including singleton kicks. `split_max_Lw` is the maximum individual signed change, `split_group_Lw` the fixed-partition change, `merged_Lw` its merged counterpart and `gap_Lw` the absolute difference. The largest discrepancy at either width was below $8.5\times10^{-15}$. The largest matched principal-root gap was $7.61\times10^{-13}$ or less. `endpoint_density_gap` compares a split group's endpoint with a single equivalent map applied to its own input. The two omission columns compare against kick-only controls. Losses on different partitions are never totaled.

## Independent magnetization and transfer tests

For each candidate $Y$, measure $z_i=\operatorname{Tr}(Z_iYY^\dagger)$ without normalization. `z_error` and `z_omitted_error` are Euclidean distances across all sites to the physical and kick-only magnetizations. `z_signal` is the distance between those controls. An error larger than the signal provides little evidence of resolving that observable, even on a passing root trajectory. These diagnostics alone cannot determine the root sign.

For small sizes and interacting 13 spins, the magnetizations come from the diagonals of two physical density replays. [Large zero-coupling controls](observe_large.py) multiply edge magnetizations at shared cluster boundaries. Tests compare both controls with direct spin evolution at nine sites and check unnormalized complex MPO measurements against explicit matrices. The largest sampled discrepancy between stored-root and density magnetizations was $1.17\times10^{-8}$ at 13 interacting sites.

[transfer.py](transfer.py) prepares a full-rank mixed product with varying Bloch directions, changes the bath order each sweep and applies parity-breaking pulses on odd anchors. The full 128-dimensional reference directly diagonalizes each output and checks positivity, trace, square residual, kick covariance and noncommutation with an overlapping bath. The actual-support helper reconstructs the two dense densities, and its loss agrees with the four-entropy calculation for all 36 standard transfer bath windows. The 11-event final omission is 0.11828.

## Reproduction

Run from the repository root. The first command after setup checks saved data and both tables without external snapshots.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export SCALE_OUT="$PWD/transition_tdvp/residual_adaptive/data"
python3 -m transition_tdvp.residual_adaptive.observe_check check
```

For a separate regeneration, allow about 12 GiB of scratch storage for roots and the shared tensor pool. Keep the same environment for subsequent grading. The command also regenerates the summaries and repeats all snapshot checks.

```sh
export DRIVE_WORK="$(mktemp -d)"
export SCALE_OUT="$DRIVE_WORK/results"
python3 -m transition_tdvp.residual_adaptive.observe_check rebuild
```

With the histories, observable files and temporary roots already present, use `observe_check fresh` in place of `observe_check rebuild`. For just the two CSV files use `python3 -m transition_tdvp.residual_adaptive.observe_table write`. The table writer verifies the frozen schedule hashes.
