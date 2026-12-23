# What limits spatial S-II-P at 1% signed-root accuracy?

[Replay and audit](README.md) · [Plan](PLAN.md) · [Policy](policy.json) · [Implementation](../compact_siip/ranked.py) · [Reference analysis](reference/README.md) · [Operator tests](kernels/README.md) · [Tolerance experiment](bath/README.md)

**Rank control helped most when a few spurious directions made later steps expensive. Faster projection helped most on the small interacting problem.** The new solver passed 15 of 22 larger transfer rows within their original limits, up from 11 previously verified. The extra four rows represent three distinct inputs. All six direct cases passed. The largest independently verified interacting crossing remains **nine spins**. Its operator applications consumed 88% of solver time. The new method still loses signed-root accuracy on larger chains well before the transition.

## Four-family comparison

All counts use the reviewed physical preparations and global test. The middle column is a fresh replay of [the reviewed commit](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/e2f5fbf0910aa9a1191bd1e251618ceca925cf43). Times in this section are single measurements on a shared host.

| Family | Reviewed record | Fresh reviewed solver | Frozen candidate, primary budgets |
|---|---|---|---|
| SWSSB | 4/5 larger | 4/5 | 4/5. Long seeded 16-site ring reached 2.75 of 8, up from 1.75 |
| S120 | 7/10 larger | 6/10, 7/10 with matched retry | 8/10. Ten polarized sites at $\gamma=1$ completed through 8 |
| Physical fermion pump | 0/7 larger | 0/7 | 3/7 rows, two distinct inputs. 16 and 32 sites reached 4.5 from 4 |
| Dynamical Markov | $V=0$ through 65, $V=0.5$ through 9 | Both retained | Both retained. At 17 sites the entire bath layer at 0.01 passed |

[Transfers](transfers.csv) give each input digest, original or doubled budget, largest raw error, time and radius at the worst guarded endpoint, reach, status and costs. Each of the first three families also passed both direct tests on both arms. The same 16-site thermal input appears twice in the prescribed grid. Counting once gives 14/21 distinct larger passes. On the previously successful eight-site polarized row the fresh reviewed solver timed out at 0.175 in 45 s. Both passed the matched 90 s replay (54.60 and 44.47 s). The candidate already passed in 37.03 s on the original budget. This recovery earns no additional pass.

| Selected candidate workload | Solver s | Worst time | Largest raw % | Reference radius % at worst | Guarded % | Outcome |
|---|---:|---:|---:|---:|---:|---|
| S120 polarized 10, $\gamma=1$ | 20.41 | .040584 | .64818 | 0 | .64838 | Complete |
| Thermal 16 | 2.70 / 2.29 | 4.5 | .70685 | .00342 | .71047 | Complete, duplicate |
| Thermal 32 | 15.48 | 4.5 | .89454 | .00824 | .90298 | Complete |
| Thermal 64, 45 s | 46.66 | 4 | .66163 | .02301 | .68484 | Preparation only |
| Thermal 64, **90 s** | 78.50 | 4.5 | .93602 | .02440 | .96062 | Supplementary only |
| Interacting 9, A+B | 855.89 | .374732 | .41637 | 0 | .41657 | Complete |

Neither reviewed 64-site run advanced past preparation. The successful longer attempt consumed 51.61 s in 64 operator calls and 15.91 s on sources, with an additional 16.95 s of observation. Both thermal starts at 1 remained stuck on time or source workspace. The pair pump reached .166667 of .5. At $\gamma=0$ the ten-site polarized short and long runs advanced from .01 to .056556 and .083933 respectively, missing the 1 and 8 targets. Their earlier action workspace failures became time stops. See [individual endpoints](new/candidate/).

## Method and safeguards

For a Hermitian spatial MPO $Y$ and a real orthonormal tangent frame $B$, the solver approximates $\dot Y=Bv$ by solving

$$
B^\dagger \big[Y(Bv)+(Bv)Y\big]=B^\dagger\mathcal L(Y^2).
$$

The same projected derivative supplies Newton corrections for finite exposures, with a density discrepancy on the right. The primary solver uses the original physical opening, clocks, channels, deterministic conjugations and exposures. It inherits the [coupled integrator](../compact_siip/adaptive.py) and [streamed source](../compact_siip/scaling.py). Only tensor information and solver diagnostics enter the new decisions. Model labels, times of transitions, observables, CMI and reference calculations stay outside these decisions.

1. **Separate retained and temporary ranks.** Store at most 80, allow a rounded two-site velocity up to 160 and charge larger transient sums. On general frames a [single real-gauge TT-SVD](../compact_siip/rank_tail.py) starts with a soft allowance of eight per cut. Double it locally until the tail meets the relaxed squared budget of $2.25\epsilon^2/(N-1)$ or the cap binds. Keep the smaller rank satisfying the nominal budget when possible. For total relative discarded weight $q$, the normalized signed displacement is $\sqrt{2q/(1+\sqrt{1-q})}$. General, closed-algebra and midpoint goals are .00035, .00013 and .00011. Bounded tiles keep the reviewed rounding rule.
2. **Test suspicious growth.** Check a tighter retraction on an affordable near-limit trial and revert to precise rounding for an excessive cut. The relative Newton tolerance can relax only when a one-direction growth forecast increases summed cubic work by less than half. A completed, relaxed single-increment channel with a strict residual miss and a 50% increase in cubic cost on any cut gets **one** strict replay from the same input, under the remaining deadline. Keep the strict result even if the new directions survive. The inherited time-step controller is separate. The [retry ledger](../compact_siip/rank_retry.py) charges the rejected work.
3. **Reuse a frame.** Apply the lower block triangle in one directional sweep and its strict transpose in reverse. Carry a moving three-bond environment. Cache stationary bases and contractions only for the current equation. Slab large projections within the scratch limit. Never truncate an arbitrary Krylov input in the action. For bounded tiles with saturated outer cuts, a smaller pivot solve checks the original unshifted residual. Other bounded frames keep the reviewed tiles. [Derivation, measured setup, peak workspace, calls and fallbacks](kernels/README.md).
4. **Try one-site continuation on broad supplied frames.** Outside bounded tiles with RMS incoming bond at least 16 and maximum at most 80, keep the incoming bond ceiling. Use warm projected solves (up to 21 iterations, requested relative tolerance .0002), a three-stage Runge–Kutta step of at most .5 and integrated quadratic interpolation of the stages at every required clock. Reject excessive initial motion $h\|k_1\|>0.25$, excessive cut above .004 or an arithmetic stop and try the general path with remaining time. A deadline returns only completed outputs. This heuristic changes the step size and tangent space as well as the action. The pump gains cannot be assigned to the kernel alone. A speed test does not bound the time discretization error.

The independent score is $\|Y-\sqrt{\rho_{\rm ref}}\|_F+\delta_{\rm ref}+2\times10^{-6}<0.01$ at **every** accepted endpoint, including the opening, submitted preparation and partial exposures. A zero radius denotes the direct numerical reference under this convention. Both margins enter a join. No phase alignment, repair of solver spectra, reference feedback or skipped clocks. Error brackets in this report use analytic truncation bounds with a double-precision numerical guard. They are not interval arithmetic. Observation runs separately. Deadlines are checked between operations, so an interrupted call can overrun the nominal limit. A resource stop never counts as a pass.
## Rank measurements and actual losses

The offline [Schmidt scan](reference/README.md) compares the worst-cut necessary rank with the smallest passing normalized TT-SVD in a tested grid. At nine sites, the state and velocity at .2 required at least 5 and 12, with sufficient tested caps 6 and 16. The reviewed trajectory stored 67. At $t_c=\ln 2$ these necessary ranks rose to 17 and 33, tested caps to 24 and 40, and stored bond to 80. At 1.2 the corresponding figures were 31 and 60, 36 and 72, and 80. Cap 40 at 1.2 lost .582% of the state and 3.19% of the relative velocity. Some early rank is avoidable, while the late physical derivative genuinely needs many directions. The snapshot scan supplies no guarantee for a sequence of compressed steps.

The [archived split check](reference/data/archived.csv) reconstructs both conventions to within $3.26\times10^{-15}$. For 17 spins at exactly .024736842105263158 the following comparison uses the same .319786% radius plus the numerical guard. The first two columns of numbers are historical. The fresh cap-80 control is the reviewed stress run. Wall times are individual cumulative measurements.

| Policy and cap | Historical upper % / s | Fresh retained | Fresh raw % | Fresh upper % | Fresh s |
|---|---:|---:|---:|---:|---:|
| Reviewed 8 | .75953 / 4.91 | 8 | .43897 | .75896 | 3.43 |
| Reviewed 16 | .75360 / 28.89 | 16 | .42436 | .74435 | 38.93 |
| Reviewed 80 | .71535 / 51.80 | 24 | .40126 | .72125 | 27.23 |
| Candidate 80 | — | 8 | .26100 | .58099 | 1.76 |

![Upper error bounds, uncertainty and retained dimensions at all 17-site spin endpoints](prefix.png)

Lines connect observed upper bounds, shading spans the corresponding lower and upper bounds, and red crosses indicate confirmed losses. The reference changes near .04, explaining the drop in the bound. The horizon is only .2. The [endpoint table](prefixes.csv) uses the tighter same-digest reference when available. [First-pass scores](precision_data/) remain available.

* Cap eight passed through .110818 (upper .96661%) and first failed at .133114 (lower 1.10733%). Cap 16 passed through .099149 then failed at .124362 (lower 1.02546%). The adaptive clocks differ. These are brackets on observed failure, not common-time rankings of the caps.
* The candidate passed through .119569 with bond 29 and failed at .146379 with bond 31. The maximum relative projected residual through **both** steps was $4.08\times10^{-5}$ and the largest compression displacement was .000364. The sampled post-rounding defect rose from .000280 to .000644. By .2, even bond 45 gave a signed-error interval of 1.375%–1.773%. The residual and local tails alone missed accumulated error.
* The [controlled 65-site bath replay](bath/README.md) starts from identical spins at .001. The first relaxed channel left rank five after sites two and three. The strict solve settled back to four. Under the 120 s diagnostic budget the reviewed, strict and one-retry controls used 2,440, 2,865 and 4,498 iterations, ending with peak bonds 21, 4 and 4 respectively. Their last eight channels cost 66.19, 7.26 and 11.51 s. None of 26 suspicious growth events survived retry. Conversely, all seven retries on the 33-site layer at .01 retained growth. The strict trial can distinguish some removable directions, but retrying every channel can waste substantial time.

## Where time went

Three fresh processes per arm per workload ran in alternating order. For the 16-site pair ring the median paired speed ratio was **2.171×** (1.995–2.201), with median paired RSS reduction 53.0%. For the seven-site interacting A+B protocol the median was **1.631×** (1.609–1.659), with median paired RSS reduction 1.6%. These are ratios within pairs, with observed ranges. Marginal medians below need not have the same ratio.

| Workload | Solver s | Peak RSS MiB | Stored / work | Iterations / solver calls | ms per measured action | Rank / step retries | Guarded peak % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pair reviewed | 8.02 | 252 | 23 / 191 | 424 / 480 | 4.04 | 2 / 2 | .24976 |
| Pair new | 3.78 | 116 | 14 / 131 | 399 / 455 | 1.40 | 0 / 2 | .28865 |
| Seven reviewed | 23.63 | 84 | 40 / 128 | 6,807 / 7,112 | 2.11 | 1 / 3 | .25304 |
| Seven new | 14.68 | 83 | 40 / 128 | 6,809 / 7,352 | .674 | 1 / 3 | .25304 |

![Component costs from the median-time repeats and log solver time for complete crossings](cost.png)

Left bars use the actual run of median duration. Other time includes setup, opening and remaining solver overhead. Right curves are single grid runs at matched accuracy. Failed extensions have no completion time. [Components](components.csv) and [paired ratios](ratios.csv) include setup, observation, retries, ranks and counters. The reviewed wrapper can include diagnostic actions outside the timed solve (483 measured versus 480 solver calls on the pair ring). The candidate uses its internal action timer where available and accounts for diagnostic projections in total time. Timers can overlap, so the bars use the balance after action, source and retraction. RSS covers the process including observation. Truncated calls can have incomplete iteration counters.

**Ablations.** The pair-ring action-only and rank-only trials took 8.37 and 3.65 s. On seven spins they took 14.32 and 30.46 s. A fixed strict candidate took 17.81 s there. All passed. These singles support the attribution of the ring gain to compression and the seven-site gain to the saturated pivot solve. Nine sites continued to use the original full tiles. The reviewed run spent 745.04 of 847.83 s on 14,484 products (51.44 ms each), the candidate 753.30 of 855.89 s on 14,689 (51.28 ms). No speedup at nine sites.

**Frozen frames.** In [matched cold solves](kernels/measurements.csv) the two-site 64-site pump action went from 7.312 to 3.724 s per call, including setup separately at .110 and 1.329 s. Peak RSS fell from 1,507 to 826 MiB. One-site sweeps used more memory. The nine-site general sweep was much slower than tiles. The large-frame tests compare equally limited iteration counts, with no claim of convergence. The polarized kernel diagnostic bypassed the reviewed controller's forecast to measure the contraction in isolation. Primary runs retained that memory budget.

**Preconditioner.** A [positive pinched inverse](kernels/README.md) drops pivot coherences in the auxiliary metric, floors Sylvester denominators at a positive threshold and uses symmetric preconditioning with an unshifted residual check. On seven spins plain and preconditioned complete runs took 25.13 and 21.55 s for 6,807 and 3,913 iterations. On a nine-site cold solve the reduction from 39 to 22 iterations still cost 3.14 versus 2.64 s including setup. The metric adds 6.42 MB there. This exploratory variant stays disabled.
## Full evolution and stress tests

[A and B scores](crossings.csv) are recorded separately. A evolves continuously from the prescribed spin opening. At each of twelve clocks B starts afresh from that arm's own A checkpoint and applies every channel in order. A full crossing needs both through 1.2. The following complete candidate runs have zero additional reference radius under the direct convention.

| Sites | $V$ | A s | All B s | A raw peak % | B raw peak % | Guarded maximum % | Worst |
|---|---:|---:|---:|---:|---:|---:|---|
| 5 | .5 | 1.07 | .50 | .11578 | .07602 | .11598 | A .05293 |
| 7 | .5 | 7.80 | 5.86 | .25284 | .24533 | .25304 | A .24914 |
| 9 | .5 | 383.29 | 472.61 | .41637 | .38919 | .41657 | A .37473 |
| 65 | 0 | 7.87 | 17.20 | .00750 | .05154 | .05174 | B 1.2 |

The seven-site calculation used 245 pivot and 53 regular tiled solves. All 402 coupled equations at nine sites used full tiles, reaching 92,160 coordinates. The [nine-site B layer](new/primary_candidate_9_0.5_0/layers.csv) already cost 35.92 s at .2 and 49.40 s at $t_c-.01$. It took 41.56 s at $t_c$ and peaked at 63.43 s at 1.2. The cost grew well **before** the transition and peaked **after** it. No isolated critical-time spike appears in this run. The refined, long, rotated, half-mix and two-copy controls passed. Fresh held-out rotation 481563 passed through 1.2 at .26957% on both arms, an A-only test.

The [independent observer](reference/README.md) propagates the interacting density by the full generator's Taylor expansion in an observer-only cell basis. It charges the series remainder, tensor discards and signed conversion to a root. Through eleven sites it can use dense propagation on this support. Larger early A checks combine a split bound, tensor Taylor propagation and, where needed, a sharper weighted estimate. At 13 sites the six-cell Taylor check covers $.04<t\le .2$ and the looser split bound applies beyond. Direct comparisons on smaller instances and refinement establish numerical consistency. Only the error ledger earns threshold credit.

| $V=.5$ sites | Equal budget s | Reviewed A reach | Candidate A reach | Last consecutive verified candidate time | Subsequent evidence |
|---|---:|---:|---:|---:|---|
| [11](eleven.csv) | 180 | .097547 | .317944 | .317944 | Budget. Peak .62472% raw, .000008% radius, .62493% guarded |
| [13](thirteen.csv) | 180 | .053947 | .235741 | .167358 | Inconclusive at .2 and .235741. Last radius alone 43.70% |
| 17 | 180 | .036566 | .200000 | .119569 | Confirmed loss at .146379 |
| 33 | 120 | .007138 | .068385 | .028136 | Later brackets cross 1% |
| 65 | 90 | .002470 | .024686 | .007913 | [A already fails at .01](bath/phase.md), 1.00177%–1.02802% |

All five attempts stopped during A, with zero B layers in the continuous protocol. The archived grid observer can give very wide raw bounds on stress rows. Use [regraded prefixes](prefixes.csv) for the tighter same-state results. The first experiment beyond nine was the [11-site run](new/eleven/steps.csv.gz). It used 147.18 s for actions alone out of 180.46 s. The [13-site run](new/thirteen/steps.csv.gz) is also a budget stop. Neither run can establish the cost of a completed crossing.

**Separately restarted early layers.** [Layer logs](bath/data/summary.csv) charge all channels and score partial steps. At 17 sites and .01 the reviewed solver finished 2/8 in 60 s and 5/8 in 240 s. The candidate finished 8/8 in both, with 1.20 s on B under the original limit, .817 s on A and .03983% guarded peak. At .001 the candidate finished all 8, 16 and 32 channels at 17, 33 and 65 sites respectively. At .01 the two larger cases finished only 12/16 and 10/32 in 60 s. None earns full trajectory credit.

## Restricted unitary bridge

Two seven-spin copies at $V=.5$, exposure $1/8$, original four-site CMI window and restricted support. Error entries are **fractions**, times in seconds. Isolated uses exact inputs, own uses independently prepared numerical inputs, total is the maximum across preparation and joined guarded endpoints. Each joined endpoint charges both input margins. The preparation timer includes both copies. Joining times are medians. The [full ledger](bridges.csv) includes ranges and the product control.

| Time | Method | CMI loss | Restricted optimum | Isolated | Own | Total upper | Prep s | Join s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| .001 | S-II-P | .00071107 | .01393279 | .00001581 | .00001585 | .00001985 | .4104 | .00325 |
| .001 | Fitted unitary | .00071107 | .01393279 | .01394045 | .01394050 | .01394450 | .4104 | .00669 |
| $\ln 2$ | S-II-P | .34776713 | .33740104 | .00001581 | .00018950 | .00357973 | 10.0068 | .01785 |
| $\ln 2$ | Fitted unitary | .34776713 | .33740104 | .33740104 | .33740109 | .33740509 | 10.0068 | .00646 |

The preparation bounds were .00000510 and .00357973. At the transition, preparing the inputs dominates the S-II-P error and runtime. The restricted lift has a large intrinsic error there. This specific joining result does not establish scalable generic interacting dynamics.

## Next experiment

Keep the cost forecast for finite channels. Test an embedded pair of half-steps on a small sample of accepted steps when the post-rounding defect rises. From identical inputs compare a stricter time step at fixed retained rank with a larger tangent at fixed step. Measure the signed error on the 17-site interval .09–.2 and charge every trial. At nine sites the separate priority is reducing the number or cost of full-tile applications without requiring arm saturation. A useful method must reduce total solve time after including setup and preserve the unshifted residual. The present data establish neither a reliable global controller nor a general complexity law.
