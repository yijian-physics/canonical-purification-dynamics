# CMI loss, local gates and tensor complexity

[Methods and replay](README.md) · [Prevalidation plan](PLAN.md) · [Physical inventory](inventory.csv) · [Coverage](coverage.csv) · [Connected histories](trajectory/README.md) · [Bridges](joins/README.md) · [Fixed-loss circuits](scramble/README.md)

**Local lift.** Small channel loss is strong evidence that a good gate exists on the specified support. On 68 low-loss interior inputs, all 68 four-site optima met 1%, yet the frozen adaptive fit passed only seven. Even a sequence of individually good gates can accumulate substantial signed error.

**Ranked S-II-P.** The solver passed both low- and high-loss probes, including 12 high-loss interior probes using a general projected solve. At nine spins we found a separate obstruction from the bond cap. At invariant loss, a change in internal spatial complexity increased the median paired time of an accurate general solve by **12.87×**. The data leave a possible residual dependence on loss unresolved.

## Test A · Independent variation of interaction and bath

The initial spin chain is all zero. We use the [reviewed open-chain generator](../dynamical_markov/model.py), continuous preparation time $\tau$, and independent bath reconstruction at each $p$. The interior probe always flips the pair starting at zero-based $N//2-1$ with probability $(1-e^{-1/4})/2$. Its exposure is 1/8. Only the physical input changes. The main grid crosses six couplings, four times and eight probabilities on each of 5, 7 and 9 spins. All 576 input roots move by at least .0294 in the probe. Each arm receives copies of the same hashed spatial state. These isolated runs exclude preparation by the solver.

For $W=S\cup B$ and exterior $E$, we record both $I(S:E\mid B)$ values and their difference $L_W=S(\sigma)-S(\rho)-S(\sigma_W)+S(\rho_W)$ in nats. On exact principal roots unfolded as $X,Z$ with active paired rows, the [single-gate criterion](../cmi_loss_lift/REPORT.md) gives

$$
d_*=\sqrt{2-2\|ZX^\dagger\|_1}\ \le\ \sqrt{2-2e^{-L_W/2}}\ \le\ \sqrt{L_W}.
$$

A large upper bound is inconclusive. A large measured optimum rules out that single gate. No conclusion about deeper circuits follows. We require signed Frobenius error plus the reference radius and $2\times10^{-6}$ strictly below .01, including both input margins for joins. All accepted physical prefixes count, with no sign or ancilla alignment. The low bin is $L_4\le10^{-4}$, the high bin $L_4\ge.1$. No primary point is within $10^{-9}$ of either threshold.

| Main grid | Four-site optimum below target | Adaptive V2 | Ranked passes | Ranked accuracy losses | Ranked time stops |
|---|---:|---:|---:|---:|---:|
| 5 spins | 142/192 | 0 | 192 | 0 | 0 |
| 7 spins | 59/192 | 20 | 192 | 0 | 0 |
| 9 spins | 58/192 | 8 | 136 | 8 | 48 |
| **All** | **259/576** | **28** | **520** | **8** | **48** |

![Optimal, refitted and connected-to-input single-gate errors by V](lift.png)

All main V2 runs chose four active sites. The largest fit was four on five spins and six elsewhere. The independently renewed marginal fit passed on the same count of 28 inputs. The fixed 4/6 control with the same proper-window ceiling also passed 28. Fixed 6/8 passed 29/192 on nine spins. It becomes 6/6 on seven spins and passes none there. The figure floors loss at $10^{-9}$ and distance at .00012% for display. Panels A and B are raw, C includes the guard. [All tested controls and pre-cut errors](gates.csv.gz) include rejected trials in the charged window.

**Matched low losses.** The [28 comparisons at equal size, time and p](low.csv) involve only $V=0,.25,.5$ and share inputs. At seven spins and $\tau=.2$, changing $p$ from .49 to .50 cuts loss to numerical zero at $V=0$, yet the guarded lift error rises from .668% to 11.535%. At $V=.25$ the same change lowers loss from $9.78\times10^{-5}$ to $8.94\times10^{-5}$ while the error rises from .884% to 11.473%. The probe displacements stay near .16 in all four cases. Test B explains the failure at $V=0$.

**Strong coupling.** None of the 156 primary inputs with $V\tau\ge1$ and displacement at least .05 had low four-site loss. No primary input reached .1 either. We kept that grid intact and ran [additional times and couplings](EXTENSION.md) and [a large-V scan](FIELD.md). At $N=5,V=64,\tau=.2,p=0$ the displacement is .20191, loss .00003075 and optimum .03777%. The 4/4 fit misses at 4.7885%. All ten low-loss, strongly coupled five-site cases in this extension miss with V2. This is a short halo on a small system in a strongly detuned regime. At seven sites and the same parameters the six-site loss is .00001586, optimum .0324% and the 6/6 fit misses at 4.67%.

The refined grid yielded **12 high-loss interior updates**. Ranked passed all 12 with worst guarded error below .00025%. At seven spins, $V=1.4,\tau=.85,p=0$, the incoming CMI is 1.19873 nats and the loss .10358. The four-site optimum is already 6.253%, the exact marginal refit 12.066% and V2 12.050%. Ranked's projected midpoint solve scores .000230%. The physical displacement is .16149.

## Connected evolution and shared inputs

Each solver prepared A from the product state and reconstructed B using its own checkpoints. Bath exposure is $-\log(1-2p)/2$ below half mixing. The ranked half-mix uses exposure nine and is scored against the exact half mixture. Above half mixing the complementary mixture includes the deterministic conjugation. The lift checks split prefixes and the independent continuous target at completed steps. A failed preparation remains a failure.

In [184 connected branches per solver](trajectory/README.md), ranked passed 184 with peak .24553%. V2 passed 22, including 15 of 84 low-loss final probes. Its first miss occurred during spin preparation 114 times, during the bath 23 times and at the probe 25 times. Branches reuse spin checkpoints. Of 365 natural bath channels, 25 had high loss. Ranked cleared those 25 endpoints and V2 missed all 25. The separate high-loss interior example above also passes from the product state with ranked, at .244% peak.

There is a genuine **positive local example**. In [step refinement](trajectory/sensitivity/scores.csv) at $N=7,V=64,\tau=1/64,p=0$, two to sixteen spin steps recover connected V2 passes with guarded peaks .309–.374%. The probe moves .2925. At $p=.5$ the loss is almost identical, .00002400 versus .00002446, and the renewed fit misses by 19.485%. Feeding the same accurate ranked preparations into V2 reproduces that contrast, .127% versus 19.48% raw. These are short transients. Of 120 original branches at .2 or later V2 passed only one, the uncoupled seven-site .2 case without bath. [Shared-input records](trajectory/scores.csv) compare the intended target to the target obtained from the submitted $YY^\dagger$. Fourteen lift inputs with measurable skew are off-domain stress tests for ranked.

**Accumulation can dominate.** At $N=5,V=64,\tau=.2$, step ceiling .0025, all 320 dissipative spin factors had loss below $8.22\times10^{-5}$ on the actual selected supports. The largest optimum was .03128% and the largest error of an implemented gate on the correct physical prefix was .07567%. Yet the connected split error reached **2.515%**. The [same recorded unitary sequence with no intermediate cuts](trajectory/corners/uncut.csv) reached essentially the same peak. Its final split error was 5.80 times the root-sum-square of the individual errors. Net cross terms account for 97.0% of the squared final error. This diagnostic freezes the gates. It does not refit an uncompressed trajectory.

![Connected and shared errors and step controls](trajectory/trajectory.png)

## What limits ranked S-II-P?

![Interior cost, rank and matched pairs including time stops](ranked.png)

The [nine-site retries](RETRIES.md) doubled the original 8 s per-arm limit on all 48 stops. Of those, 34 passed, seven missed and seven remained time stops. Thus 170/192 have a verified pass at one of the two allowances. We keep the initial observations for statistical analysis.

The exact outgoing root needs bond greater than 80 at a single cut on 15 of 192 inputs. An independent [Schmidt-tail calculation](tails.csv) proves this constraint alone excludes 1% on all eight first-attempt accuracy misses and five of the seven retry misses. At $V=2,\tau=2,p=0$, loss is .05623 nats. The initial, outgoing and differential velocity ranks at relative 1% are 138, 137 and 153. The bond-80 lower bound is 3.872%, ranked errs by 4.709%, and its largest reported relative linear residual is only .000058. Two retry failures instead have output rank lower bounds 67 and 70, velocity ranks 115 and 100 and residuals .0146 and .0120. An individual cut lower bound below 80 cannot certify global compressibility or solve accuracy.

**Residual loss dependence.** On the main grid, [49 disjoint matched pairs](matched.csv) have the same size, time and linear kernel, root, target, update and velocity ranks within a factor 1.25, displacement within 1.20 and at least fivefold loss contrast with larger loss at least .001. Both ranked updates pass in every pair. The median higher/lower loss time ratio is 1.066, interquartile range .936–1.345 and full range .158–5.65. Only eleven pairs cross the low threshold. None reaches the high bin. Requiring Ritz estimates within a factor two leaves 25 pairs with median 1.23. The comparison cannot exclude a remaining effect.

We held out one complete coupling at a time. [Prediction scores](prediction.csv) use standardized ridge and logistic models with unit penalty and an unpenalized intercept. Continuous outcomes use natural logs. The loss predictor uses $\log_{10}\max(L_4,10^{-10})$. Complexity includes size, observed kernel, normalized cut ranks, incoming bond and entropy, motion, supported spectral and first-trial Ritz ratios, and excess output rank over 80. The measured-work model additionally includes projection dimension, working bond, iterations, matvecs and residual. These are descriptive regressions using offline information. The projection spectrum estimate is a short Krylov diagnostic.

| Held-out score, lower is better | Size | Complexity | Add loss | Measured work | Add loss to work |
|---|---:|---:|---:|---:|---:|
| Log runtime RMSE, 528 completed | .661 | .477 | .468 | .389 | .394 |
| Brier score for any nonpass, 576 | .07537 | .03625 | .03631 | .02115 | .02119 |
| Brier score for error among completed | .01498 | .001459 | .001458 | .001360 | .001359 |
| Log process RSS RMSE | .255 | .350 | .345 | .292 | .289 |

Unadjusted Spearman correlations of log loss with runtime and nonpass were .433 and .370. Complexity accounted for 94.7% of held-out log-time variation, size alone 89.7%. Adding loss to complexity raised that figure to 94.9%. Held-out runtime RMSE changes sign across the six folds. Memory has a strong size dependence and the extra predictors do not improve on size alone. The worker high-water RSS includes past observations. Reused inputs, censoring, eight completed primary errors, host contention and poor low/high overlap limit inference. No independence claim follows.

## Test B · Fixed loss with different tensor costs

We used five independent seeded Haar sequences per case and nested depths 0, 1, 2, 4, 8, 16. Each nearest-neighbor gate stays in a single component of the buffer or exterior. No gate touches the probe. Conjugation commutes with the channel, preserving both CMIs, optimal error at the fixed support, displacement and density spectra. The full Sylvester eigenvalues are pairwise sums of root eigenvalues. Their invariance follows from the checked spectra. The projected spaces can change. The [circuit audit](scramble/README.md) tracks the original partition separately from any adaptive support.

* **Change the fit marginal.** At the seven-site zero-loss example the 4/6 polar training residual is $9.38\times10^{-12}$ but the joint span has dimension eight. The identity extension misses a displacement of .115353. A single exterior gate across the fitting boundary doubles the span to 16. V2 then passes below .000204% on every sequence with no appreciable change in the optimum or loss. [Independent reconstruction](scramble/span.csv) resolves the error outside the training span. In the opposite direction, [moving two spectators](scramble/data/swap.csv) changes the early bridge 6/8 error from .064085% to 2.28186% at the same loss .000002469 and optimum .006063%.
* **Preserve the fit marginal.** Append four idle sites to that seven-site state and scramble only outside all fitting queries. The fit marginal changes by less than $2\times10^{-15}$. V2 stays at 11.5355%. Ranked remains below .000203%. Its retained bond grows 4 to 64, working bond 24 to 128 and projected dimension 916 to 5,632. Operator calls fall from 33 to 25 while median time per call rises from .274 to 6.20 ms. Peak RSS rises from 71.6 to 238.5 MiB.

| Accurate ranked probes | Depth 0 median | Depth 16 median | Paired time ratio [range] |
|---|---:|---:|---:|
| 11 sites, general sweep, zero loss | 27.12 ms | 349.02 ms | 12.87 [12.58, 17.11] |
| 16 sites, orbit, low loss | 4.14 ms | 113.65 ms | 27.43 [27.23, 28.09] |
| 16 sites, orbit, high loss | 4.11 ms | 114.34 ms | 27.69 [27.44, 28.78] |

These [30 separate fresh processes](scramble/timing.csv) alternate depth order over five seeds per case. Total median times including preparation on the first row are 31.91 and 355.95 ms. The sequences measure internal-cut complexity at the same physical loss. Growth often saturates near depth four. At $V=2,\tau=.5,p=.15$ the seven-site interior maximum effective input rank remained 36, limiting that contrast.

![Fixed-loss curves for nested circuits](scramble/paired.png)

**Bridge cross-check.** In [142 isolated two-copy joins](joins/README.md), displacement is .337401 and ranked's two-direction orbit solver passes every row, including 100 high-loss inputs. Four auxiliary orbit-disabled probes also pass. V2 passes only the ten low-loss rows. At half mixing the measured loss is .347767 and optimum 33.7401%. Across six contrasts matching every bond, the median high/low ranked time ratio was 1.011 [.944, 1.637]. This result is specific to orthogonal branches.

## Coverage and next experiment

The [1,174 interior records](probes.csv) include retries and supplemental cases. The [inventory](inventory.csv) separates the complete 5/7/9 primary grid, early controls, 32 uncoupled larger probes and eight interacting 11-site probes. Ranked passes all 32 uncoupled probes through 25 sites. At 11 interacting sites it passes two, times out on five and hits a workspace limit on one. Larger interacting grids remain unmeasured. The fixed-loss 11- and 16-site controls include idle sites and are distinct from physical chains of those sizes.

The most informative next test is a factorial experiment on genuinely interacting interior inputs. Independently vary loss and the internal Schmidt spectra, match displacement, supported conditioning and backend, and cross the bond cap only in a labeled auxiliary arm. For the lift, record how much **target displacement** lies outside the marginal training span and test a multi-context fit on that quantity. This separates a remedy for missing fitting directions from the independent problem of coherent accumulation.
