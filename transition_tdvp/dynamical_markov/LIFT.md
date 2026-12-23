# Fitted physical lifts from the product state

[Study](REPORT.md) · [Cost and accuracy](lift_data/summary.csv) · [Loss distributions](lift_data/losses.csv) · [Offline prefix diagnostics](lift_data/prefix_optimum.csv) · [Figure PDF](lift_data/lift.pdf)

The gate width and the amount of state information used to fit it matter separately. **None of the tested schemes with a proper fitting interval reached 1% through both clocks.** With the full physical marginal, a gate omitting one end succeeded on the noninteracting controls at five and seven sites. Adding interactions spoiled that result. A full-chain fit and full-chain gate provide a useful global comparison.

![Errors of actual trajectories, channel-level losses on exact prefixes, and accuracy versus cost](lift_data/lift.png)

Panels A and B show the interacting seven-site trial with maximum step 0.05. Every B point is independently reconstructed. C compares the exact optimum with the gate fitted on the evolving numerical state, both applied to the same exact prefix. Values below $10^{-9}$ nats or $10^{-8}$ error are placed at those plotting limits. D includes measured endpoints and every prefix. Horizontal bars span timing repeats where available.

## What each run measures

The [lift](lift.py) starts from the paired-site product $|00\rangle^{\otimes N}$. The symmetric step of size $h$ is a half diagonal layer, a full layer of all XX dissipators and XX rotations, then the reverse half diagonal layer. The middle physical maps commute with each other. We sweep dissipators left to right before rotating. Each classical mix uses $p=(1-e^{-0.3h})/2$. Physical unitary gates use row-major $U\otimes U^*$ permuted into adjacent physical and reference indices. The time grid subdivides each checkpoint interval evenly under the step ceiling.

For each dissipator, center an active interval of width $w$ and a fitting interval of width $r$ around the support, clipping at open ends. [Repository routines](../local_lift_comparison/core.py) trace all reference spins and exterior sites from the current numerical amplitude, giving the physical fit marginal. We apply the prescribed channel to that marginal. Unfold the two principal marginal roots with the active paired sites as rows. The fitted rotation is the polar factor of the output times the input adjoint, with an identity regularizer of $10^{-12}$ in the combined span. It extends by identity on the orthogonal complement. The connected update applies this unitary to the incoming MPS, truncates local spatial splits to the stated bond cap and normalizes. We retain the signed amplitude, including any non-Hermitian component. State preparation, fitting and compression never query the observer.

**Fixed-time reconstruction.** At each checkpoint $t$, duplicate the current A state. Apply the $m$ physical bath channels in increasing site order. For $p=1-e^{-t}>1/2$ apply $XIX$ over the three-site interval before fitting the mix at $1-p$. The S-II-P schedule places this deterministic conjugation after its own mix. The two exact maps commute, so their complete channels agree. Intermediate targets follow each implementation's order. At $t_c$, this lift fits the half-mix directly. We never recycle the bath output.

The [offline scorer](lift_observe.py) evaluates A gates against independently split physical states, and every completed A step against the unsplit physical evolution. Each B prefix starts with the exact physical spin-only state at that time. These reference prefixes evolve only for scoring. The tables give absolute Frobenius distance to the principal root, including the first channel from the product. There is no sign correction or optimization over ancilla gauges. For success the peak plus $2\times10^{-6}$ numerical allowance must be below 0.01. This guard covers the observed reference discrepancies, without interval certification. See the [independent transition checks](TRANSITION.md).

## Results

The following maxima include split prefixes. A1 stops at physical time one. B includes bath substeps and all B checkpoints through 1.2. Both also includes A through 1.2. Here $h_{\max}=0.05$.

| $N$ | $V$ | Gate / fit | Cap | A1 | B | Both |
|---:|---:|:---|---:|---:|---:|---:|
| 5 | 0 | 4 / 5 | 16 | .001209 | .001205 | .001209 |
| 5 | .5 | 4 / 5 | 16 | .012769 | .048249 | .048249 |
| 5 | .5 | 5 / 5 | 16 | .001771 | .001754 | .001771 |
| 7 | 0 | 4 / 6 | 32 | .065959 | .649273 | .649273 |
| 7 | 0 | 6 / 7 | 32 | .001480 | .001476 | .001480 |
| 7 | .5 | 4 / 6 | 32 | .151688 | .606612 | .606612 |
| 7 | .5 | 6 / 7 | 32 | .008424 | .033473 | .033473 |
| 7 | .5 | 7 / 7 | 32 | .005949 | .011133 | .011133 |
| 7 | .5 | 7 / 7 | 64 | .002413 | .002382 | .002413 |

**Step, rank and halo controls.** At seven interacting sites the maximum split-only error falls from .009682 to .002413 to .000603 at step limits .1, .05, .025. At cap 16 even a full gate stays near .08 across those three choices. Cap 32 misses despite a final B error .00735, because an earlier substep exceeds .011. At cap 64 the narrower 6 / 7 gate still misses with peak .03271. At seven noninteracting sites the 6 / 6 gate with cap 16 misses by a large margin, while 6 / 7 at cap 32 succeeds. At five noninteracting sites holding cap 16 and width four fixed, enlarging the fit from four to five cuts the peak from .738 to .00121.

**Timing.** The fastest measured passes in the scan are all global controls. Wall times sum the full spin trajectory and all independent B layers through $t=1.2$, charging spin evolution once. The first four rows show medians and ranges from three timing replays. The last two are single runs. Other settings in [the summary](lift_data/summary.csv) include single timings. Small timing differences need not be reproducible.

| $N$ | $V$ | Step limit | Cap | Peak error | Time (s) | Range (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0 | .10 | 8 | .004844 | .123 | .122–.142 |
| 5 | .5 | .10 | 16 | .007103 | .155 | .153–.163 |
| 7 | 0 | .10 | 8 | .005933 | 1.761 | 1.651–2.167 |
| 7 | .5 | .10 | 64 | .009682 | 3.589 | 3.246–3.742 |
| 9 | 0 | .08 | 256 | .003952 | 250.92 | — |
| 9 | .5 | .08 | 256 | .006850 | 262.14 | — |

At seven sites the width-four, fit-six trials cost 1.721 s and 2.160 s for $V=0$ and .5, respectively. Neither passed. At nine sites and $V=.5$, the global run used 266.6 MiB peak process RSS, including observers. The observer cost an additional 116.19 s. Across all six fastest settings the peak endpoint norm drift was below $3.5\times10^{-14}$, Hermiticity defect below $6.4\times10^{-13}$ and negative-part norm below $1.1\times10^{-8}$.

**Larger and later systems.** The [nine-site full lifts](lift_data/nine_endpoints.csv) include all split prefixes. Their worst errors come from the A step endpoints. The smaller fixed-window trials use width four, fit five, cap eight and step ceiling .05. On noninteracting chains of 9, 17, 33 and 65 sites the worst measured endpoint errors are .859, 1.165, 1.365 and 1.411. All four fail by $t=.0575$ or sooner. At nine interacting sites this setting reaches .779. We score every completed A step and B endpoint for these failed scaling trials, without the additional gate-prefix diagnostics. Beyond nine sites the independent observer is the exact constant-bond noninteracting root.

A through $T=8$ includes $t_N=\ln((N-1)/2)/.6$. Both full-cap global lifts at five and seven sites remain below .00242 peak for the two couplings. At seven interacting sites width four, fit six, cap 16 reaches .510. At 129 noninteracting sites width four, fit five, cap eight, step limit .1, the A endpoint error reaches 1.414 at $T=8$ and B at $t_c$ is 1.414. These are observed failures for the listed settings. The full marginal approach would require a $2^{129}\times 2^{129}$ density matrix there. We make no complexity inference from three small global sizes.

## Natural losses and the cost of a limited fit

For a physical support $S$ and window $W=S\cup B$ with exterior $E$, the marginals on $B$ and $BE$ are unchanged by the channel. The measured CMI loss equals the increase of the total physical entropy minus the entropy increase on $W$. The [prefix experiment](lift_prefix.py) measures each loss on its exact incoming split state. It separately checks the best active unitary using both exact global roots, a fresh fit from the exact six-site marginal, and the gate from the numerical trajectory. The last three distances apply the respective gates to the **same** exact incoming root before compression. All three are offline diagnostics.

| $V$ | Layer | Events | Median loss | 95th percentile | Max loss | Max fitted gate error |
|---:|:---|---:|---:|---:|---:|---:|
| 0 | A | 186 | $\lesssim 10^{-13}$ | .003413 | .003856 | .01191 |
| 0 | B | 36 | $\lesssim 10^{-13}$ | .26104 | .28625 | .59025 |
| .5 | A | 186 | .0004985 | .005812 | .006549 | .01049 |
| .5 | B | 36 | .005507 | .26455 | .28133 | .46352 |

These seven-site data use width four, fit six, cap 32 and step limit .05. **Large losses occur naturally in the bath layer.** At $V=.5$ the central bath mix at $t_c$ loses .24176 nats. The optimum is .20777, the fresh fit gives .43026 and the implemented gate gives .43465. The largest loss occurs later, at $t=1$. The continuous sweep has much smaller individual losses yet accumulates substantial root error.

**A zero-loss update can still be hard to fit.** At $V=0,t_c$ the last bath mix has zero loss to numerical precision. The optimal error is $7.3\times10^{-9}$ while a fresh polar fit from the exact six-site marginal gives .41957. Even perfect knowledge of that marginal does not make this fitting rule select the right global extension. The implemented gate gives .37833 and the connected error after that gate is .61822. This distinguishes local existence, local recovery from a chosen halo and accumulated trajectory error.

## Circuit and accounting checks

Disjoint endpoint cones from the doubled product imply $|C_N|\le 2\epsilon+4\epsilon^2=.0204$ at 1% global error. At $t_c$ the target has $C_N=1$, so a unitary circuit requires at least $\lceil(N-1)/(2(w-1))\rceil$ layers. The [depth table](lift_data/cones.csv) schedules gates in order, parallelizing only disjoint intervals. At $N=65,w=4$ the required minimum is 11, the gate list has depth 225 and 3,488 serial operations. At $N=129,w=4$ the corresponding figures are 22, 226 and 4,288. The circuit bound alone cannot explain the failures. Marginal reads have additional dependencies and the MPS truncations are nonunitary.

* [Summary](lift_data/summary.csv) uses **both** for the peak across A and B. The common grid uses the listed physical checkpoints. Individual rows report the time of the enclosing physical step for a prefix. A8 includes the extra late-time physical endpoints. Every failed attempt remains in the tables. Unmeasured fields are empty.
* [Primary endpoints](lift_data/primary_endpoints.csv) and [full-cap refinement](lift_data/refine_endpoints.csv) give cumulative wall-clock seconds under single-thread BLAS. The standalone time includes the cost of reaching the requested physical time plus its own bath layer, if applicable. Amortized time accumulates the A trajectory once and every requested bath layer to date. Setup includes the product input. The first finite fitted channel opens support. There are no auxiliary opening calls or adaptive retries.
* Per-path counters separate fit and coherent gate construction, local action, and block assembly plus SVD and normalization. They exclude previously discarded B copies. Total times include bookkeeping and unitarity checks. The independent observer is timed separately. RSS is the high-water mark of the process including observers and earlier runs in a group. The work bond is the largest possible local unfolding rank given the active block dimensions. The stored bond is measured after truncation. The discard column accumulates squared singular weights before normalization. The unitarity diagnostic checks the rotation and compact basis Gram defects separately and sums their norms.
* Each detailed group also saves compressed gate logs. The event columns use zero-based indices. The field `p` holds either a mixing probability or a coherent angle. `error` is the connected error, `local` the fitted gate error on the exact prefix, and `fit_residual` the internal marginal residual. The endpoint column `negative` is the Frobenius norm of the negative part of the Hermitian component. `corr` is the reference endpoint correlation. The timing replays score completed endpoints and omit repeated gate-level observations.

## Reproduction

Run in the repository root. The primary and refine cache options write numerical inputs for separate bridge probes outside the repository. [Code and tested parameter grids](lift_run.py) use binary64 and complex128. Updates and observations are deterministic. The complex gate test uses random seed 149.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python3 -m pytest -q transition_tdvp/dynamical_markov/test_lift.py
python3 -m transition_tdvp.dynamical_markov.lift_run primary --cache /private/tmp/lift_dm
python3 -m transition_tdvp.dynamical_markov.lift_run refine --cache /private/tmp/lift_dm_full
for group in controls halo scale late long_scale nine repeat
do
  python3 -m transition_tdvp.dynamical_markov.lift_run "$group"
done
python3 -m transition_tdvp.dynamical_markov.lift_prefix
python3 -m transition_tdvp.dynamical_markov.lift_audit
python3 -m transition_tdvp.dynamical_markov.lift_plot
~~~
