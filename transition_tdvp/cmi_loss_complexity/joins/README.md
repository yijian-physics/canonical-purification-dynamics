# Two-copy XX probes

[Predeclared rows](PLAN.md) · [Main data](data/grid.csv.gz) · [Paired timing](data/pairs.csv) · [Additional probability contrasts](data/contrasts.csv) · [Audit](audit.py)

This is an **isolated** measurement. Each of two copies of the same $N$-spin state receives its own finite bath layer at probability $p$. The numerical probe acts across their join at fixed exposure 1/8. Varying $p$ changes the incoming state. Orthogonality of the two output branches keeps the signed displacement fixed at .337401, even as loss and supported gate accuracy vary.

The grid contains 123 probes at $5+5$ sites and 19 at $7+7$. Both main arms use each physical input once. The table bins by common **width-four** loss and reports guarded passes. All 571 individual attempts finished within budget. Ranked used the two-direction orbit on every default call.

| Arm | Low, $L_4\le10^{-4}$ | Intermediate | High, $L_4\ge.1$ |
|---|---:|---:|---:|
| Adaptive V2 | 10/10 | 0/32 | 0/100 |
| Fixed 4/6 cap 32 | 10/10 | 0/32 | 0/100 |
| Fixed 6/8 cap 32 | 7/7 | 5/27 | 0/93 |
| Ranked S-II-P | 10/10 | 32/32 | 100/100 |

The low-loss inputs are all at .01 with $p=0$. **None of the 40 probes with $Vt\ge1$ has low bridge loss** at either width four or six. The minimum losses there are .05054 and .01836 nats, respectively. The corresponding smallest optimum errors are 7.49% and 3.19%. At $p=.5$ the measured loss is .34776713 nats and the optimum is 33.74010% at widths two, four and six. The grid thus separates the two methods on high-loss inputs but provides no strong-coupling, low-loss bridge evidence. Seven-site halves outside $V=0$ omit 6/8 as predeclared for memory.

![Fit errors, controlled interaction sweep and paired orbit times](joins.png)

Dots for fitted errors include application, spatial truncation and the numerical guard. The optimum is the intrinsic single-gate distance. The last panel shows medians and ranges across three alternating fresh pairs per base case.

## When fitting breaks down

* In the original .001 schedule on $5+5$ with $V=.5$, the width-four optimum is 1.39328%. The 4/6 fit gives 1.39404% before compression. At width six the optimum is .00606%, the 6/6 fit gives 2.28186% and the 6/8 fit gives .06408%. V2 queries six sites and accepts a two-site gate fitted from five. Its guarded error is 2.63480%.
* With $V=2,t=.01,p=0$, $L_6=2.58\times10^{-8}$ nats and $d_*(6)\approx6.15\times10^{-7}$. The 6/6 fit still misses at 2.73166% guarded. Adding a one-site halo on each side gives .00116%. All seven no-halo 6/6 controls fail. The restricted 4/6 cap-eight sweep passes only the last-mentioned low-loss input.
* At $5+5$, $t=.2,p=0$, $L_6$ rises from .000526 to .000753 nats over the six couplings. These are intermediate losses. The optimum remains between .128% and .240%. Guarded 6/8 errors at $V=0,.25,.5,1,2,4$ are .302%, .547%, .957%, 1.812%, 3.384% and 5.536%. At $V=4$ the precompression error alone is 5.536%. Access to a nearly optimal gate through the local fit is the limitation here.

## What the orbit comparison identifies

On the low-loss $5+5$ input at $V=2,t=.01,p=0$, V2 and ranked give .01269% and .00198% guarded peaks. In three [fresh paired repetitions](data/pairs.csv), solver times are 14.59 [14.40, 14.61] ms and 3.97 [3.86, 4.07] ms respectively. The within-pair V2/ranked median ratio is 3.68 [3.59, 3.73], or 2.27 [2.25, 2.28] including independent cold input construction. On the high-loss $V=2,t=.5,p=.5$ input, V2 fails, so its time earns no speed comparison.

The [post-grid extension](EXTENSION.md) matches $t=.01,p=0$ against $p=.5$ at each of ten $(N,V)$ choices, with three alternating fresh process pairs per choice. The loss at width four changes from about $5.16\times10^{-6}$ to .347767 nats. The peak 1%-tail rank across cuts stays at three for both roots, their signed difference and the exact endpoint velocity. All 60 ranked calls pass with 13 steps and a two-dimensional projection. The median of the ten case-level median high/low solver time ratios is **.990 [.837, 1.637]**. Six cases match the full [supplied bond profile](data/profiles.csv), precisely those matching the maximum bond, and give **1.011 [.944, 1.637]**. The ranges span case medians. Raw paired spreads appear in the [contrast table](data/contrasts.csv). The input entropy and finer tail ranks can change. This is a noisy comparison on a special backend under shared host load. Neither independence nor an effect on the general solver follows from these timings.

The four `disabled` rows bypass only the orbit test by returning no candidate. The same ranked solver then uses its midpoint path. These auxiliary calls pass at both probabilities in the two selected low/high corners with 61–234 matrix-vector products and projected dimensions above two. At $V=2$ they take .166 and .196 s, each including one retry. These are single-run cost observations.

## Measurement details

[run.py](run.py) builds the half densities with the physical observer, converts the principal roots using an absolute $10^{-9}$ TT-SVD tail per cut, and orthogonalizes the joined train. Each method receives a distinct copy of the same tensors. The maximum measured conversion distance for the pair is below $2.31\times10^{-9}$. Independent high-precision reference export uses the baseline TT conversion with relative singular-value cutoff $10^{-14}$. At each accepted exposure the observer combines the two orthogonal branches in the original physical basis. It verifies their orthogonality on each half. For the reference export error $e$ per half the additional allowance is $(2e+e^2)(\sqrt{1-q}+\sqrt q)$ at the largest exposure. Both $2\times10^{-6}$ guards apply. The input, support opening and all accepted steps count. Solver inputs receive no parity data, observer state or couplings.

The signed output trace and hashes are in `steps_signed`. `queries` lists every tried fit, `r` bills their union and `chosen_r` identifies the selected proposal. The reference uses direct physical entropies on the active marginal and the disjoint union of scaled spectra for the output entropy. The compressed optimum is checked against dense nuclear norms at width four. `before_cut` applies the submitted gate to the exact input and `refit` independently refits from the exact marginal. Spatial cut displacement, polar defect, depth and component timers refer to the actual numerical gate. Fixed controls only change widths, cap and the fixed flag of V2.

The `_r01` and `_r6` suffixes give the largest per-cut Schmidt rank for relative Frobenius tails .01 and $10^{-6}$, not whole-chain compression guarantees. `_entropy` is the largest operator entropy in nats. The exact velocity at the final positive exposure is parallel to the branch coefficient vector $(-\sqrt q,\sqrt{1-q})$. The two orthogonal copies have identical cubic moments. At positive exposure $u$ the exact projected operator therefore has condition number $1/\sqrt{\tanh u}$. `kappa` records its maximum at accepted positive exposures, 31.623. The singular opening is separate. `max_res` is the backend-reported relative residual. Direct two-dimensional orbit solves have no Krylov counts. General diagnostic calls retain matrix-vector counts, timing per action and retries.

The raw table uses seconds, MiB, nats and fractional errors. Every standalone `total_s` includes cold observer input construction, conversion and the numerical call. To amortize a grid of arms on one case count `prep_s` once. Observation of the supplied outputs, including geometry and complexity, is separate in `observer_s` and shares the reference across arms. Process high-water readings in the main grid are cumulative across preceding arms and observers. Fresh timing processes isolate that memory. File I/O and interpreter imports are outside solver time.

## Reproduction

From the full repository root with the parent study dependencies, verify saved results with the first block. The second writes a fresh campaign to a temporary directory. Rerunning those commands with the same `out` resumes completed records. Archives are calibrated to this host's inventory. Fresh numerical ranks and timing can vary.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
D=transition_tdvp/cmi_loss_complexity/joins
d=transition_tdvp.cmi_loss_complexity.joins
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.audit"
python3 -m "$d.figures"
```

```sh
out=$(mktemp -d)
python3 -Bu -m "$d.run" grid --out "$out"
python3 -Bu -m "$d.run" pairs --out "$out"
python3 -Bu -m "$d.contrast" "$out"
python3 -Bu -m "$d.profiles" "$out"
python3 -m "$d.audit" --out "$out"
python3 -m "$d.figures" "$out"
```
