# How far can a local lift and ranked S-II-P follow interacting dissipation?

[Methods](METHOD.md) · [Replay](REPLAY.md) · [Plan](PLAN.md) · [Lift ledger](lift.csv) · [Ranked ledger](ranked/scores.csv) · [Late runs](long.csv)

## Findings

**1. Both solvers reached 17 interacting sites through time 2 under sustained small loss.** This result uses a second, uniformly screened protocol at $V=.5$. The original spin history exceeds the loss cutoff already on seven sites. The screened result uses genuine interactions during every segment, with their largest measured effects early in the evolution. The late state is close to maximally mixed. There is no corresponding claim for a strongly entangled late state.

| Screened coupling | Largest verified through 1 and 2 | Through 3 | Lift gate / gauge span | External columns → retained | Bond / work | Peak through 2 |
|---|---:|---:|---:|---:|---:|---:|
| .5 | **17** | 7 | 5 / 17 | 132 → 20 | 12 / 48 | ≤.998810% |
| 1.4 | **9** | 7 | 5 / 9 | 306 → 20 | 23 / 92 | .51379% |
| .83, rotated holdout | 7 | — | 5 / 7 | 100 → 20 | 13 / 52 | .1896% |
| 0, control | 7 | — | 5 / 7 | 25 → 16 | 5 / 20 | .0155% |

Sizes require both complete six-site loss coverage and a passing signed grade. Resources refer to the longest chain through 2. Reaching 17 does not fill the 13-site gap in signed grading. At $V=.5$ both completed 33 sites without a full grade, and both stopped on 65. At the shorter .25 control with step ceiling .0025, both original $V=.45,1.4$ lift tests passed at seven sites. Their separate finite exposures exceed the loss threshold.

**2. The faster solver depended on size and host load.** At seven sites and .5, three alternating pairs gave median ranked/lift wall ratio **1.36** (1.17–1.43). At 17 sites the lift cost 37.78 s plus 347.96 s to grade. Ranked cost 56.25 s plus 321.37 s to grade, so **ranked was slightly cheaper including grading** on those first verified measurements. On a fresh 17-site replay, ranked also used less solver time, 21.75 s versus 34.78 s. Its worst signed bound was .722807%. The two methods use different error margins. On bare seven-site spins ranked was also faster than the successful frozen sweep. No trend in asymptotic cost follows.

**3. Generic high-loss performance including preparation reaches seven spins in the new interior experiment.** At $V=1.4,t=.85$, $L_4=.10358$ nats, a projected update from its own preparation passed at .314%. The matched isolated update was 3.23 times faster than stock at the median. The full run had no speed gain. A prepared $7+7$ bridge passed using the orbit shortcut. The nine-spin interior case had intermediate loss. **The interacting crossing beyond nine remains open.** At seven sites and .5 the new lift first missed the bath at .2. The frozen six-site sweep lasted to 1.0, where its fitted single-gate error almost equaled the 1.98% optimum.

**4. The limiting mechanism changes with the protocol.** For the screened series verification runs out first at .5. At 1.4 the lift also hits its rank cap and the physical loss bound widens. In the crossing, window placement and the best possible supported gate constrain the lift. Ranked has difficulty with spin preparation before reaching the critical bath. Next, compare a second overlapping gate with the best single placement at identical union size. For ranked, vary enrichment and solve tolerance separately on the first failed spin interval, measuring the ambient residual and discarded velocity. These tests would separate support from prediction and rank pressure from iterative error.

![Peak signed bound, cost against error, work and access versus size](results.png)

## A. Calibrate the physical regime independently

The study starts at [the reviewed base](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/c8ff45db81a8631198c339e37548b2a58a13e7e2). Later local commit `3e103c9` added separate six-site experiments. No later implementation is included. The [matrix](matrix.json) fixes the schedules, budgets and blind case. The [screening schedule](screen.json) was recorded after checking physical losses, and [both policies](frozen.sha256) were fixed before opening the rotated case. The study preserves the original [isolated and connected lift tests and scrambling inventory](../causal_sweep_lift/REPORT.md). The letters A and B below refer to the new experiments.

Use the vacuum and the [open spin generator](../dynamical_markov/model.py) with unit XX, field .8 on the even sites, ZZ strength $V$ between consecutive even sites, and XX jump rate .15 per bond. Use the centered, clamped six-site window for physical classification throughout, with four and eight as diagnostics. For a single channel on $S$, loss is the decrease in $I(S:E\mid W\setminus S)$ in nats. The [physical survey](physical/README.md) gives the actual mixtures, extra probes at semigroup exposure 1/8, sums, square-root sums, interval derivation and errors. It includes no bath reconstruction in A.

* At seven sites, original .0025-step controls at .45 and 1.4 reproduce peak $L_4$ of .00003538 and .00007639. The central finite probe at .25 gives $L_6=.000137$ and .001049. At the common .025 ceiling, $L_6$ first exceeds .0001 at .475 and .275 for .5 and 1.4. The bare model fails even the larger-chain lower-bound test through 17.
* In the alternate protocol apply independent X flips with probability .30 from vacuum, then the original spin evolution for each fixed interval $h$, followed by X and Z noise sweeps in that order at probability $(1-e^{-2h})/2$. This defines a discrete physical schedule. The common loss test uses the prescribed split factors, independently of either solver's numerical steps. The continuous comparison replaces only the spin segments by exponential evolution. Individual solver iterations never relabel the loss.
* At 17 sites and .5, all 4,117 scheduled mixtures satisfy the six-site criterion. Peak loss is in $[4.785,96.16]\times10^{-6}$ nats, sum in $[.000945,.001038]$ and sum of square roots in $[1.017,1.635]$. These are numerical enclosures from entropy accounting over the whole chain. The independent physical survey cost 355.17 s, separate from either signed grade. At 1.4, the bound at 17 straddles the threshold. At nine sites the scheduled peak is .00003957, while the extra finite probe reaches .00011111. The claim covers scheduled losses only.
* At nine sites, signed-root differences from matched screened $V=0$ reach 1.312% and 3.544% for .5 and 1.4. Distance from vacuum reaches about 1.383. By time 2 the interaction differences are down to .00663% and .02753%. The original model's corresponding peak differences are 49.3% and 95.6%. Screening makes the long trajectory much easier.

![Loss and best supported error across widths](physical/loss.png)

### Where the computation goes

In the older six histories the sweep retained all $4^7$ coordinates on 3,396 of 3,432 mixtures. Here it did so on 1,634 of 1,647 screened calls at seven sites and .5. It passed at .01608%, costing 62.33 s with bond 64. In a 12 s nine-site pilot, 290 of 321 calls had more than four exterior columns, 30 used the warm sweep and just three used moments. At 65 sites 315 of 458 exceeded four and none used moments. The bare nine-site sweep first missed at the 642nd factor, a mixture in the .5 layer at zero-based site 4. Its guarded error was 1.053%, while the highest completed common clock before the miss was only .231%. The correlation between fallback and drift motivates the redesign. It does not establish causation.

The [new controller](METHOD.md) compresses the joint boundary directions, solves a local supported response, transports bounded signed residuals and fits an orthogonal rotation. It applies a paired unitary before each explicit TT compression. At 17 sites the depth was 3,684. Among 4,117 mixtures, 4,070 had over four exterior columns and 2,848 accepted residual history with age at most five. No retained fit reached the full coordinate count. The largest real train occupied 54,592 bytes, the largest message 1,081,344 bytes and estimated workspace 13,926,912 bytes. Canonicalization plus the local indicator took 1.60 s and prediction plus fit 17.04 s. Maximum unitarity defect was $2.35\times10^{-14}$, maximum cut displacement .000030 and summed displacements .03624. Fresh fitting touched at most five sites per update. The gauge span reached 17. A local gate with a full-chain center sweep gives no strict bounded-information guarantee.

| Screened path | Lift peak / common (%) | Ranked peak / common (%) | Solver s, lift / ranked | Grading s, lift / ranked | Process MiB, lift / ranked |
|---|---:|---:|---:|---:|---:|
| 7, .5 | .1001 / .0983 | .0430 / .0375 | 13.51 / 13.75 | 14.52 / 6.24 | 82 / 79 |
| 7, 1.4 | .3630 / .3591 | .0425 / .0366 | 20.60 / 25.01 | 17.76 / 6.73 | 82 / 113 |
| 9, .5 | .1416 / .1395 | .0519 / .0450 | 16.53 / 86.19 | 242.20 / 210.29 | 229 / 98 |
| 9, 1.4 | .5138 / .5098 | .0486 / .0414 | 26.70 / 93.22 | 270.50 / 164.07 | 212 / 135 |
| 17, .5 | ≤.99881 / .87857 | ≤.72281 / .40913 | 37.78 / 56.25 | 347.96 / 321.37 | 82 / 107 |

These are the designated measurements, with in-process peak RSS, including interleaved dense checks at small sizes. The separate density job initially saved wall only. Its independent replay used 283.72 MiB. The lift's sign replay used 116.55 MiB. The common trajectories include the physical clock endpoints. Strict grading also covers every required prefix. At 17 sites the worst continuous bound for each occurs at .325 before refresh. The lift's split bound peaks at .987802% at .425, the continuous endpoint at time 2 is bounded by .108437%, and the worst grade has just .00119 percentage points of headroom. The comparison includes all 7,889 lift factors and 3,142 accepted ranked states. The [sign calculation](ranked/CERTIFICATE.md) uses numerical safeguards in double precision. A split-versus-continuous root distance at 17 was not separately measured. The observed signed intermethod difference at 2,887 physical endpoints peaked at .27804%. This consistency check was excluded from grading.
A [fresh numerical replay](recheck.json) rebuilt both 17-site trajectories and their independent density reference from an isolated export of the staged files. Every split and continuous bound matched exactly. Lift and ranked solver times were 34.78 and 21.75 s, with observer costs of 279.24 and 257.31 s. These are the cheapest verified 17-site measurements. The reversed solver order relative to the first measurements precludes a reliable timing advantage at this size.

### Timing, revisions and holdout

The three alternating seven-site .5 wall pairs were 6.59 / 9.43, 8.88 / 10.41 and 8.77 / 11.94 seconds. Median CPU ratio was 1.365. Ranked's own paired improvement over stock was **6.29×** (4.45–6.81×), using .0430% of signed error versus .00993% for stock. A two-correction projected center solve and looser tolerances reduce the cost of the frequent small exposures. See [ranked details and residuals](ranked/README.md). The change from small-system tiles to spatial contractions affects comparisons across sizes.

The cheapest passing solver measurements at seven sites and .5 were 4.42 s for the new lift and 7.74 s for tuned ranked, including diagnostics and pilots in the search. At nine sites the cheaper lift setting took 14.17 s with .7447% error. It cost 350.09 s to grade and missed at 1.4 in the .975 layer at 1.00023%. At nine sites and 1.4 the cheapest verified runs were the two in the table. Ranked cost less including grading there, 257.29 s versus 297.20 s. The 17-site lift also has a first ungraded run at 56.0 s. Wall times varied strongly with host load. Only the paired repeats estimate timing ratios. No speed calculation uses a miss, timeout or unverified path.

The first four-site pilot encountered SVD nonconvergence in the .525 layer. Other initial misses and the rejected run remain in [the ledger](lift.csv). A second SVD driver now retries the same matrix. Fixed five- and six-site pilots at 1.4 gave .5646% and .1419%, costing 10.6 and 23.5 s. The adaptive policy trades some of that accuracy for cost.

| Seven-site diagnostic through 2 | Sampled peak optimum | Peak fitted error | Root-sum-square of fitted errors | Peak live split error | Peak splitting alone |
|---|---:|---:|---:|---:|---:|
| Frozen .5 | .00273% | .00274% | .01353% | .01545% | .00529% |
| New .5 | .00960% | .01108% | .08826% | .09987% | .00529% |
| New 1.4 | .03041% | .04132% | .32757% | .36284% | .01118% |
| Same 1.4, memory off | .03041% | .03116% | .29602% | .56455% | .01118% |

These are raw distances. Apply the fitted gate to the exact incoming root before compression to isolate prediction and support error. Compute the optimum where the exterior has at most four sites, covering 1,647, 1,590, 1,636 and 1,640 mixtures respectively out of 1,647. The peaks need not coincide. Memory improves the trajectory despite a larger worst isolated fit. Truncation and alignment of successive errors both enter the difference. The aggregate cannot uniquely identify either contribution.

On the rotated seven-site $V=.83$ holdout the screened lift and tuned ranked passed at .1896% and .04428%. The sweep passed at .0417% but cost 51.6 s. The new lift used 12.0 s. The holdout jointly changes the coupling and physical coordinates, with the same vacuum. Unitary covariance limits what it can say about different generators. In the [direct six-site transfer](regression/README.md), stock and tuned ranked passed 6/6. The published adaptive lift passed 0/6 and the new policy 2/6, seeded SWSSB and biased S120. It failed the pair cases and both physical pump cases. The vacuum pump worsened to 44.71% for the lift and .383% for tuned ranked. No SWSSB parity register was added.

### Coverage and censoring

At .5 the [larger ranked follow-ups](long.csv) and [lift runs](lift.csv) distinguish numerical completion from signed verification.

| N | Lift s | Ranked s | Outcome through 2 |
|---:|---:|---:|---|
| 13 | 46.30 | 31.05 | Both finished, physical loss bounded, signed grade missing |
| 17 | 37.78 | 56.25 | Both verified |
| 25 | 99.36 | 51.29 | Both finished, sampled loss and no complete signed grade |
| 33 | 145.37 | 77.45 | Both finished, sampled loss and no complete signed grade |
| 65 | 180.01 | 180.01 | Stopped inside the 1.125 and .70 layers, respectively |

At 1.4 the 13-site lift finished ungraded in 156.3 s. At 17 it completed through 1.025 and stopped in the 1.05 layer with bond 32. The corresponding 40 s ranked pilots stopped during .625 and .35. At 25, 33 and 65 shorter 20–22 s pilots only were run for this coupling. Larger uncoupled screening runs were sampled physically without a full paired validation series. The stretch to 3 was verified for the new lift at seven sites only. No full-budget larger stretch, 11-site screened series or all-size blind sweep was attempted. The original uncoupled ranked control through 65 passed both bare and connected checks.

## B. Loss through the crossing

[Physical clocks and individual maps](probes/baths.csv) · [Interior and bridge data](probes/README.md) · [Own preparations](probes/prepared.csv) · [All settings](jobs.json)

![Endpoint correlations, per-channel losses and supported error](probes/crossing.png)

Use the original chain from time zero. At each of the 12 published clocks through 1.2 reconstruct the bath with $p=1-e^{-t}$ on a fresh copy of each solver's own spin state. Include the exact half-mix at $\log 2$ and both sides at distances .1, .01 and .001. Above half-mix the inherited two drivers put the commuting deterministic conjugation on opposite sides of its complementary mixture. All intermediate operations in each ordering are graded. No bath output goes back into the spin path. Loss refers to a specified physical channel. At nine sites and .5 the endpoint CMI peaks near $\log 2$ at the crossing, while the second bath's centered losses are .2654, .1448 and .0003 nats at widths four, six and eight.

**Connected.** At seven sites and .5 tuned ranked passes at .84275% (common .75512%) in 7.89 s. At 1.4 it passes at .78829% (common .62336%). The original ranked control at .5 gives .25304%. On bare .5 spin evolution the stock ranked and frozen sweep pass through 2 in 6.20 and 24.7 s. The new short-memory lift already misses bare spin at .5. At seven sites the first connected miss of the new lift is the second bath mixture at .2, guarded 6.344%, exact-input fit 6.323%, optimum 4.631%, cut .074%. The frozen sweep first misses at 1.0 with 1.989%, fit 1.981%, optimum 1.981%. The latter optimum is below the adjacent-checkpoint exclusion threshold. At 1.4 the frozen sweep first misses at $\log 2-.01$. At nine sites and .5 it misses at .2 with 1.608%.

At nine sites, .5 and the critical second mixture, the centered six-site optimum of 12.54% excludes one such unitary between two passing checkpoints with negligible cut. Shifting the same width one site left reduces the optimum to .371%. Even the best four-site choice costs 23.10%. This isolates placement sensitivity. It leaves overlapping recovery circuits open.

Tuned ranked misses in spin preparation at .29361 on nine sites (.5), .24368 on nine sites (1.4), and .10349 on eleven sites (.5). Further .5 pilots reached confirmed errors at 13 and 17 and budget stops at 25 and 33. At 65 the pilot also registered a spin error. Large-chain lift pilots were limited to 12 or 18 s and have only short supported reference prefixes. Further full-budget runs at these failed sizes and a complete large 1.4 series were omitted. The earlier nine-site pass with a different policy and budget remains part of the [published comparison](../rank_controlled_siip/REPORT.md). The tuned uncoupled 65-site crossing passes at .05175%. This study has no new verified interacting size record for that crossing.

**Isolated versus prepared.** All 12 original and two additional seven-site high-loss interior probes passed stock and bounded-trial projected solves. The sweep missed all 14. For the $V=1.4$ example, the trial cuts matvecs from 57 to 17. Three alternating pairs give median isolated speedup 3.225 (2.819–3.394) with .3162% versus .000230% guarded error. From vacuum the trial cost 9.69 s plus .071 s for the update at .31371% peak. Stock took 7.41 s plus .203 s at .24927%. The sweep's .131% preparation error became 1.195%. Here $L_4=.103581$ but $L_6=.012210$. The six-site .9663% optimum leaves very little fitting margin. At nine sites $L_4=.097375$ falls below the large threshold while the 1%-relative update and velocity ranks rise to 91 and 103. The working rank reached 320. An isolated looser solve passed at .8406% in 14.47 s. There is no prepared nine-site high-loss claim.

**Bridge.** The critical two-chain input gives .347767 nats and 33.7401% optimal error at each of widths four, six and eight. On two independent seven-spin preparations the 14-spin orbit update passed with .3581% peak, charging 24.23 s for preparation and .0215 s for the join. At $5+5$ the corresponding peak is .1653%. With the shortcut disabled only the **isolated** critical ten-site join was checked, giving .000400% in .446 s. The frozen lift missed every prepared join. No larger generic prepared bridge is established.

**Matched scrambling.** In the auxiliary eleven-site control, changing only the exterior at fixed four-site partition preserved the spectra and near-zero loss to $10^{-9}$ while the input bond grew from 4 to 64. A general midpoint solve rose from .086 to 2.04 s and passed both. A separate interacting scramble at fixed $L_4=.06231$ left the four-site optimum invariant, while the sweep queried six sites and its error changed. These controls distinguish a tensor-cost effect from physical loss. They do not prove a universal separation.

## Scope of the evidence

The outcome is a finite-size gain on a specified screened schedule, plus a marginal cost gain on generic individual exposures. The full original interacting crossing and reliable long-time transfer across unrelated generators remain unresolved. The strongest evidence against using loss alone as a cost estimator is the combination of the scrambling control, the dependence on placement and the growing cost of preparing the input. See [replay and validation](REPLAY.md) for inventories and budget accounting.
