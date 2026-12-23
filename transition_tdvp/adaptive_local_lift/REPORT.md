# Where a local unitary lift competes with ranked S-II-P

[Reproduction and data guide](README.md) · [Plan](PLAN.md) · [Revised policy](REVISION.md) · [Connected results](runs.csv) · [Ranked results](ranked_runs/summary.csv) · [Bridges](bridges/README.md) · [Transfers](transfers/README.md)

**The strictly local lift wins on cost early in the interacting evolution. Ranked S-II-P wins on coverage through the crossing.** At $V=0.5$, the revised lift verifies the spin trajectory A and both complete bath reconstructions B through $t=0.01$ at every tested size from 5 to 65. It uses at most four active sites and reads at most six. By $0.2$ it fails B even on five sites. Ranked S-II-P clears all twelve A+B clocks through 1.2 on five, seven and nine sites. Neither solver demonstrates a 17-site A+B crossing. The measurements bracket a change in which method is useful, without identifying a universal crossover time or an interacting Markov length.

## A measured local gain

Each timed 17-site run starts from the physical product state, evolves A continuously through .001 and .01 and applies eight bath channels at each clock to fresh copies of its own A. The same time limits and signed-root threshold apply to all four arms. [Three alternating blocks](pairs.csv) of fresh processes ran in forward, reverse, forward order. The ratios below are medians of within-block ratios with their full ranges. Only the `series` blocks enter this table.

| Method | Peak guarded error | Solver seconds, median [range] | Median RSS, MiB | Time divided by adaptive time |
|---|---:|---:|---:|---:|
| Adaptive V2, cap 32 | .27437% | .0930 [.0922, .0944] | 74.8 | 1 |
| Original 4/6, cap 8 | .24077% | .2374 [.2368, .2477] | 88.7 | 2.58 [2.51, 2.66] |
| Original 4/6, cap 32 | .24075% | 1.673 [1.648, 1.676] | 528.1 | 18.02 [17.46, 18.16] |
| Ranked S-II-P | .01622% | 2.516 [2.494, 2.529] | 90.7 | 26.83 [26.66, 27.44] |

Ranked achieves substantially smaller error. This compares cost at the agreed 1% threshold. Adaptive and both fixed lifts reach the same maximum support and information widths. The cap-eight competitor also limits the retained bond more tightly than V2, which reaches nine. Their peak temporary SVD dimensions are 128 and 36 respectively. Depth falls from 70 to 64. Compact gate rank actually rises from 32 to 64. A separate set of pairs under heavier contention also favors V2 over cap eight. Absolute timings vary considerably on this shared host. All other timings below are individual observations.

**Fresh rotated validation.** The second seed 1031837 perturbs coefficients and rotates local axes including the bath. All three V2 repeats pass the early interval at .15551%. Original 3/4 at cap eight misses at 1.997%, while 4/6 at cap 32 passes at .13904%. A competitive 4/5 cap-eight run also passes at .57464% and costs less in the single [second-seed sweep](clocks.csv). The adaptive overhead can outweigh its savings. V2 fails by .2 and reaches 59.68% over the complete attempt. Ranked verified the rotated **A-only** test through 1.2 at .25085%. There is no matched rotated ranked B claim.

## What scales over the short interval

![Fixed passing windows, fractions against log size and cumulative costs](sizes.png)

| Sites | 5 | 7 | 9 | 11 | 13 | 17 | 25 | 33 | 65 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 peak through .01 (%) | .0869 | .1416 | .1705 | .1950 | .2240 | .2744 | .3542 | .4191 | .6135 |
| Smallest passing fixed pair tested | 3/4 | 4/5 | 4/5 | 4/5 | 4/6 | 4/6 | 4/6 | 4/6 | 4/6 |
| V2 depth at second B | 22 | 29 | 36 | 43 | 50 | 64 | 92 | 120 | 232 |

The fixed grid orders tested pairs first by $w$, then by $r$. Each listed pair passes at cap eight. At 17 sites, 4/5 at cap eight misses at 1.370%, and 5/6 at cap 16 misses at 3.585%. Widening the action while leaving too little halo can harm the fit. At 65 sites V2 uses 6.15% of the chain for its largest gate and 9.23% for its largest query, taking 1.24 s in one run. The five-site fit can read four sites. Evidence for locality comes principally from the larger sizes. The increase in global error and depth cautions against extrapolating the fixed widths to arbitrary $N$.

Ranked completes through .01 at 25 sites. At 33 and 65 its second B layer reaches 11/16 and 6/32 channels within 60 s. At 65 the A error already has a lower bound of 1.00177% at .01. Both larger ranked A+B runs verify through .001. Crosses in the plot are stopped runs.

## Approach, crossing and later times

Every spin step checks split prefixes and a separate unsplit physical endpoint. B starts from a copy of the numerical A checkpoint, uses the prescribed ordering, exact finite half-mixes for the lifts and deterministic conjugations, and never feeds back. Every completed layer remains in the record after a failure. The twelve positive [clocks](../dynamical_markov/model.py) include $\ln 2$ and offsets of .1, .01 and .001 on both sides. All values below use the continuous trajectory from zero.

| Sites, interacting | V2 last verified A / A+B | V2 B peak at .2 | V2 peak through 1.2 | Ranked peak through 1.2 | Ranked A + all B seconds |
|---|---:|---:|---:|---:|---:|
| 5 | .0575 / .01 | 6.59% | 69.23% | .1160% | 1.40 |
| 7 | .29829 / .01 | 8.61% | 60.19% | .2530% | 9.69 |
| 9 | .24914 / .01 | 11.77% | 74.63% | .4166% | 1045.00 |

At seven sites A is still accurate at .2 with .3240% guarded peak. B already fails. Its layer peaks rise from 47.28% at $t_c-.1$ to 58.69%, 60.11% and 60.19% at $t_c$. On the other side they fall to 60.11%, 58.88% and 47.97%, then reach 45.03% at 1 and 47.29% at 1.2. A itself has reached 8.12% by the crossing. Later B errors include that preparation history. The [clock ledger](clocks.csv) separates the incremental B, A plus one B and A plus all B costs. At .2 those V2 costs are .058, .564 and .612 s. At the transition they are .089, 2.881 and 3.177 s. At 1.2 they are .069, 5.584 and 6.257 s. These are failed trajectories.

![Matched time and error around the transition, exact input versus connected updates and CMI loss](through.png)

**Global controls.** The nine-site strictly local 6/8 cap-32 lift still misses through .2 at 1.928%. Giving the original lift all the information yields interacting peak errors of 4.825%, 3.351% and .6853% for 4/5, 6/7 and 8/9. Only the last passes through 1.2, at cap 80 and 249.55 s. Full-chain gates pass at five sites with cap 16 (.1773%), seven with cap 64 (.2415%) and nine with cap 256 (.6852%, 367.76 s). Seven at cap 32 misses at 1.114%. The nine-site global controls use the published .08 step ceiling. All global runs are excluded from local gains.

**Uncoupled control.** Ranked passes through 1.2 at 5, 7, 9, 17, 33 and 65, with .05174% peak at 65. V2 again loses B by .2. The 33-site run also exhausts its time. At 65 the original V1 and V2 attempts stopped on [SVD failure](data/interruptions.csv) after .01. A fresh shorter V2 run verifies through .01. An [independent retry](recovery.py) from zero changed the LAPACK driver once on a finite 72 by 52 split matrix, missed accuracy by .2 and exhausted 120 s after 1.0. The [published full nine-site control](original.csv) took 343.32 s at $V=0$ and exceeds the 120 s comparison limit.

## What drives the error

Let $W=S\cup B$ contain the channel support $S$ and a buffer, $E$ its exterior, and $R\supseteq W$ the fitting region. Here $B$ inside a CMI denotes the buffer. For incoming density $\rho$ and $\sigma=\Phi_S(\rho)$, measure the incoming CMI and the loss separately in nats. Unfold the two exact normalized roots with active paired rows as $X,Z$. The polar optimum on those rows obeys

$$
L=I_\rho(S:E\mid B)-I_\sigma(S:E\mid B),\qquad
d_*=\sqrt{2-2\|ZX^\dagger\|_1}\ \leq\ \sqrt{2-2e^{-L/2}} .
$$

A small loss controls the best single action at that support. It leaves open whether a marginal fit discovers that action, and how successive signed errors accumulate. Only a large **optimum** establishes a single-gate obstruction. A deeper circuit could have a different causal cone.

**Bridge at fixed XX exposure 1/8.** At .001 on two five-site halves, width four has $d_*=1.39328\%$. At width six the optimum is .006063% and the CMI loss is only $2.469\times10^{-6}$ nats. The 6/6 fit still errs by 2.28186% despite a residual below $10^{-12}$. Fitting at 6/8 reduces that error to .064085%. The two additional physical sites increase the joint training span from 2 to 32 dimensions. The actual input norm outside the span drops from .06776 to $1.39\times10^{-6}$. At $t_c$ all three tested widths 4, 6 and 8 have an optimum near 33.74%. This time even exact fitting cannot resolve the error on those supports.

![Width and information halo at fixed physical channel](bridges/halo.png)

[The bridge study](bridges/README.md) separates exact inputs, shared numerical inputs from each producer and two independently charged preparations. Ranked passes 24/24 isolated and 24/24 independent joins across 5+5 and 7+7. V2 passes 0/24 in either mode. A separate fixed 6/8 join on the same early adaptive halves passes at .001 and .01 for both sizes. It exceeds the default ceilings. At the critical seven-site join V2 on ranked inputs stays near 33.74%, while its own pair already has 81.18% input error and the overall score reaches 84.85%. See [the clock and loss plots](bridges/crossing.png) and [the revised comparisons](bridges/revised.png).

**Natural channels on seven sites.** The [original 4/6 run](data/original/) at cap 32 and step ceiling .05 reproduces a maximum A optimum of .42147%, a final A error of 18.9429% and a worst B score of 60.661%. The [V2 replay](data/natural_0.5.csv.gz) uses identical exact split A prefixes and the physical B prefixes. It measures loss both at the selected support and at common width four. The largest excess of $d_*$ over the bound was $1.75\times10^{-8}$ or less. Small supports additionally check the direct dense trace norm.

| Maximum across dissipative updates | Loss, nats | Optimum | Refit on exact input | Numerical gate on exact input | Connected after cut |
|---|---:|---:|---:|---:|---:|
| 186 spin updates | .00655 | .4215% | .9424% | 1.0470% | 18.9344% |
| 36 bath updates | .28133 | 22.596% | 45.144% | 45.400% | 60.190% |

Each column can peak at a different update. The comparison isolates sensitivity to the fit and to its history without assigning additive error shares. The spin trajectory shows substantial accumulation even when every optimum is below 1%. Bath operations additionally encounter an intrinsic support limit.

**Interventions from identical tensor digests.** In [one-factor trials](data/branches.csv) at the .2 bath, the raw peak is 8.6083% at 4/6, 4.9244% at 4/7 with global information, 26.099% at 5/6 and 8.6082% after doubling cap 32 to 64. The latter removes the measured discard there. Halving the incoming A step reduces its split error from .1570% to .1317% and endpoint error from .32384% to .31648%. On complete trajectories the V2 peak instead goes from 60.19% at .05 to 61.09% at .025 and 60.29% at .1. More biased fits can offset smaller splitting errors. Disabling the marginal check or action comparison gives 8.60884% through .2. Dividing the budget by the cumulative fit count plus one gives 8.60949%, and tightening the cut with cap 64 gives 8.60679%. None solves the bath problem.

## Independent large-system checks

![Seventeen-site spin uncertainty and nine-site cost versus accuracy](precision.png)

At 11 and 13 sites the individual V2 spin endpoints at .2 are within 1%, but the split bounds are inconclusive and the B peaks are 14.01% and 15.97%. Ranked verifies A through .2 and times out after 2/5 and 0/6 bath channels there. Neither earns that interval.

**At 17 sites all V2 unsplit A checkpoints from .09 to .2 pass individually.** At .2 the [reobserved distance](data/refinement.csv) .009390840 plus the [weighted radius](data/weighted27.csv) .000560552 and .000002 gives .009953392, or **.99534%**. The rank-27 reference trial includes its distance to the previous proposed root, sign defect, Taylor and compression losses and a trace-norm bound using [positive block weights](ranked_runs/README.md#independent-reference-refinements). The looser original bounds remain in the clock table. Some split prefixes starting in the step to .05 remain unresolved. The last consecutive certificate is .01 and later B was outside the 17-site probe. Ranked verifies A through .12 with upper .99769%, definitively misses at .13 with lower 1.05176% and stops on time at .19.

The signed score is $\|Y-\sqrt{\rho_{\rm ref}}\|_F+\delta_{\rm ref}+2\times10^{-6}<.01$ at every required endpoint, with both margins on joins. A lower bound at least .01 confirms loss. Overlap with the threshold is inconclusive. There is no phase alignment, gauge choice in scoring, positivity repair or reference feedback. The guard is a double-precision allowance without interval arithmetic.

For $N\le9$ the [observer](connected.py) propagates dense split states and independently checks continuous targets. [Larger unsplit endpoints](large.py) use dense cell Taylor references through 13, the reviewed early radius or the 17-site tensor Taylor reference in its stated range. The separate split observer encodes physical bits as the binary difference of neighboring edge bits with zero boundary bits. XX flips one edge bit and odd-site Z is a two-edge parity. At $V=0$ the split cells evolve independently. At $V=.5$ the observer retains the current diagonal suffix and drops earlier diagonal rotations when the next mixing block starts. For a fixed trajectory of random flips, the probability of departing from its basis parity on edges $J$ is at most $\sum_{j\in J}\theta_j^2$ for cumulative absolute X angles $\theta$. Dropping $e^{-ixP_J}$ costs at most $2|x|\|\theta_J\|_2$ in pure-vector norm after removing a scalar phase on that reference trajectory only. Sum the bounds, then multiply by $\sqrt2$ for projector distance and use joint concavity of root affinity for the mixture. This explains the loose late split bounds. All physical basis reductions are confined to observation.

## What the adaptive solver does

The [public policy](local.py) evolves a single paired-site MPS of the signed root. Every coherent update is $U\otimes\bar U$. For a channel it reads $\rho_R$ from the current MPS and forms $\Phi_S(\rho_R)$. It unfolds their two principal roots into active rows, fits the regularized polar rotation on the joint column span and extends by identity elsewhere. The cutoff on span singular values is $10^{-13}$ relative, with $10^{-12}I$ added to the reduced cross matrix. The fitted gate acts on the actual incoming purification. The local roots never replace that state.

1. Move the orthogonality center to the support and hold its exterior bases fixed across trials. Clip ceilings to $w\le4$, $r\le6$, $r<N$. Shift at boundaries. The [second freeze](REVISION.md) uses the full local ceilings if $1-\mathrm{Tr}(\rho_S^2)>.03$ and two halo sites beyond the gate ceiling are available.
2. Otherwise begin at the support length $d$ with $r=\min(d+2,r_{\max})$, or $r=d$ for isolated product cuts. Compare the output's physical and conjugate reference reductions on the active window with the channel target and its conjugate. Take the larger discrepancy and compare it with the polar residual.
3. With budget $\epsilon=.002$, try an extra halo site if either error exceeds $\epsilon/4$ or the trial displacement exceeds .07. Measure the action gap on the same input. Prefer the enlarged fit if the gap exceeds $.05\epsilon$ or the marginal check improves or ties. Try both ceilings if the retained check, residual or quarter-gap exceeds $\epsilon$. Accept this expansion only if it reduces the larger of check and residual. Restart small on subsequent calls when eligible. The larger local trial drives the online decision. Step doubling is an offline diagnostic.
4. Check every rotation and basis for unitarity before truncation. Split by spatial SVD with squared tail target $(2\times10^{-5})^2/(w-1)$ per cut, subject to cap 32. Normalize and record the exact displacement from the untruncated proposal as $\sqrt{\sum \mathrm{discard}+(1-\mathrm{norm})^2}$. Repeat both marginal checks after compression. These tests detect some fit failures but cannot certify a signed global error.

Only the current tensors, channel, geometry and policy enter these choices. There is no clock, CMI, known solution, model label or second propagated state. The union of all queries in one call includes rejected candidates. Canonical gauge moves can traverse the chain and are timed. Cached marginals and active blocks expire on each update. The [tests](solver_test.py) include complex inputs, rotated bases, rank deficiency, gauge consistency and direct comparisons. The [audit](audit.py) checks the selected support and all recorded trial windows and requires defects below $10^{-8}$.

**Costs.** In the first matched 17-site V2 trajectory, 64 fits including probes contribute to 140 channel operations. Marginals, roots, polar work, action, checks and splitting took approximately 8.2, 19.1, 24.9, 9.9, 4.9 and 18.5 ms, respectively. Setup, copies, gauge motion and other overhead are charged to the total. The inclusive fit timer overlaps these components. When exterior bond product exceeds 24, the [kernel](solver.py) contracts the two halves over their reference and exterior indices before joining. [Random bond-16 probes](data/kernel.csv) reduce traced marginal allocations from 50.40 to 1.31 MB at $r=6$ and 201.59 to 4.46 MB at $r=7$, with differences below $5\times10^{-16}$. At $r=7$ the action allocation grows from 12.85 to 50.40 MB as $w$ rises from five to six. The full fit block has $4^r\chi_L\chi_R$ elements. Half contractions still need terms of order $4^{\lceil r/2\rceil}\chi^2$ plus the $4^r$ density and the active block still grows as $4^w$. These savings apply to bounded windows.

## Transfer and scope

The [transfer audit](transfers/README.md) checks preparations, openings, clocks, seam routing and the fermionic parity convention. A Jordan–Wigner string outside a queried marginal cancels under its physical partial trace. The gain term keeps the sign inside the window. Gaussian and exact marginal calculations are separate observers.

| Matched transfer grid | Ranked | Original | Adaptive V1 | Adaptive V2 |
|---|---:|---:|---:|---:|
| Six-site direct | 6/6 | 0/6 | 0/6 | 0/6 |
| SWSSB | 4/5 | 0/5 | 0/5 | 0/5 |
| S120 | 8/10 | 3/10 | 0/10 | 3/10 |
| Fermion pump | 3/7 | 0/7 | 0/7 | 0/7 |

The 22 larger rows include one repeated pump input. V1 lost all three earlier S120 passes. On identical inputs a tighter cut had little effect, while restoring 4/6 recovered accuracy. This motivated the mixedness rule before the second validation seed. V2 recovers fair S120 at eight and ten sites and dephased ten through 8 (.52996%). The separate historical pure-start dephasing run also passes (.66777%). These are regression checks. The V2 pump misses at 8.1502% and 12.2567% on 16 and 32 sites. On 64 sites gain 11 already gives a lower bound of 1.0290%. That replay stopped deliberately after 14 gains. Ranked timed out before a complete step there. All seven larger ranked misses are time stops.

**Conclusion.** The predeclared cost criterion is met by complete early interacting trajectories with proper, bounded queries. There is no general local replacement for ranked evolution in these data. The first obstacle at small loss can be poor action on parts of the input absent from the polar fit. Near the transition the measured single-gate optimum itself becomes prohibitive. The next discriminating test is a bounded sequence of overlapping gates with a measured causal cone, evaluated on the same physical prefixes and charged for every query.
