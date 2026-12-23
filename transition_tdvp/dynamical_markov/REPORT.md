# Can a local gate follow a dynamically generated Markov-length crossing?

[Transition and references](TRANSITION.md) · [Lift trajectories](LIFT.md) · [Projected solver and bridge](METHODS.md) · [Spatial MPO crossing](CROSSING.md) · [Initial spatial trials](SPATIAL.md) · [Legacy replay](legacy/REPORT.md) · [Reproduce](README.md)

**The bridge separates the algorithms more clearly than the runtime comparison does.** At the crossing, a single four-site unitary misses by at least 33.74%. S-II-P advances a global operator using the same two-site physical channel. Starting with two independently prepared seven-site interacting chains, its worst bridge error was 0.193%. Across the actual evolution, both methods reached 1% through nine spins, using resources that grow rapidly with system size.

| Test | Fitted unitary lift | S-II-P |
|---|---|---|
| Early bath state, bridge at .001 | Width four fails even at the optimum. Width six with an eight-site fit passes on two five-site halves. | Passes on both sizes and couplings. |
| Bath crossing, bridge at $\ln 2$ | Every tested window excluding both remote ends fails. An unrestricted gate can map the roots exactly. | Passes with a short opening and seven projected steps. |
| Continuous evolution A and fixed-time reconstruction B | The fastest passing fits used the whole chain. No tested proper fitting interval passed both experiments through 1.2. | The new small-system solver passes through nine sites. The original spatial solver misses on seven interacting sites. |
| Scaling with $V=0$ | Width four fails by .0575 or earlier on the 9–65 site scan. | The [one-site spatial solver](CROSSING.md) passes through 1.2 at 17, 33 and 65 sites. The earlier two-site solver missed at 65 by .01. |
| SWSSB, S120 and pump | Historical comparisons preserved. | All 27 short, seven long and five spatial controls reproduced. The two historical failures remain separate. |

## One update, two loss regimes

Two copies of the same open chain start in a product across the join. At each probe time we pause all other terms on a fresh copy. We apply the same XX bridge at exposure $1/8$ and measure the loss of CMI across its window. The table uses B at $V=0.5$. The fit sees one additional physical site per side. The optimum and the fit use an exact input for diagnosis. S-II-P uses its **own** two prepared halves.

| Time | Sites per half | Gate width | Loss (nats) | Optimal unitary error | Fitted error | S-II-P bridge peak |
|---|---:|---:|---:|---:|---:|---:|
| .001 | 5 | 4 | .00071107 | .013933 | .013940 | .001397 |
| .001 | 5 | 6 | .00000247 | .000061 | .000641 | same update |
| $\ln 2$ | 5 | 4 | .34776713 | .337401 | .337401 | .001464 |
| .001 | 7 | 4 | .00071107 | .013933 | .013940 | .001547 |
| $\ln 2$ | 7 | 4 | .34776713 | .337401 | .337401 | .001932 |

![Optimal and fitted bridge errors versus loss and width, then S-II-P over the bridge exposure](figures/bridge.png)

**Small must be judged against the tolerance.** A loss of .000711 nats is much smaller than the crossing loss. It still exceeds the .0001 sufficient scale for a single ideal gate at 1%. On the seven-site interacting critical input the four-site bridge fitted after a full-width lift preparation gave .337414 error. After a width-four preparation it gave .853325. The local obstruction survives even when the incoming numerical error is small.

At the same critical point the S-II-P update alone took a median **13 ms**, compared with **7.4 ms** for the failed four-site fit after a full-width preparation. Charging both preparations gives 3.49 s and 7.28 s respectively at the probe settings. The latter times include reaching the checkpoint and reconstructing it twice. They are separate from the faster single-chain settings below. [Windows](bridge_data/windows.csv) · [All probe costs](bridge_data/probes.csv) · [Every exposure](bridge_data/exposures.csv)

## What happens during the evolution?

We used $N=2m+1$ open spins, initially all zero, with unit XX couplings and XX jumps of rate .15 on all bonds, field .8 on even sites and coupling $V$ between consecutive even sites. In B, each initially excited local bath decays once at rate one, flipping the two odd spins surrounding its even site. We reconstructed each endpoint independently from each method's own continuous A trajectory. All targets are physical principal roots after tracing out the baths. **These are fixed-time reconstructions.** We did not integrate a singular reduced generator through the crossing.

The independent joint evolution agreed with reconstruction within $5\times10^{-15}$ in root norm. For $V=0$ the measured length exponent on the two closest fit windows, one on either side, was 2.000024 and 1.999976. At $V=0.5$ the critical five-spin endpoint CMI was .69756868 nats. The doubled endpoint correlation equals one and the CMI stays at least $\ln 2$ at the crossing for either coupling. We cannot extract a reliable interacting exponent from three sizes. [Length and physical CMI](TRANSITION.md)

![Seven interacting spins, signed errors at accepted times and across each reconstructed bath layer](figures/through_time.png)

The curves show seven interacting spins, lift step ceiling .05, and the standard small-system S-II-P policy. At width four the largest **natural** one-channel loss was .00655 nats in A and .28133 in B. At the critical central bath update the optimum error was .20777. Conversely, at $V=0$ the last critical bath event had negligible loss and optimum error below $10^{-8}$, but the polar fit from its exact six-site marginal missed by .420. A small loss can permit a local unitary without identifying it from that marginal. [Per-gate checks](lift_data/prefix_optimum.csv)

## Cost at the same signed accuracy

We required the peak Frobenius distance to the positive root, plus a numerical reference margin of $2\times10^{-6}$, to be strictly below .01. Scoring includes the opening, every accepted step, the lift's split prefixes on passing settings, and each bath substep against its own reference. No gauge, phase or sign adjustment enters the score. Some failed large-size lift controls have only endpoint checks. The times charge one A trajectory and all 12 positive-time B reconstructions through 1.2, excluding independent observation.

| $N$ | $V$ | Lift peak | S-II-P peak | Lift seconds | S-II-P seconds |
|---:|---:|---:|---:|---:|---:|
| 5 | 0 | .004844 | .009070 | .138 | .328 |
| 5 | .5 | .007103 | .009070 | .178 | .307 |
| 7 | 0 | .005933 | .009302 | 1.829 | 2.897 |
| 7 | .5 | .009682 | .009302 | 3.255 | **2.579** |
| 9 | 0 | .003952 | .009529 | 250.92 | 187.93 |
| 9 | .5 | .006850 | .009529 | 262.14 | 94.44 |

![Passing costs by size and seven-site error versus cost for different numerical settings](figures/cost.png)

Rows at five and seven sites use [three alternating replays](siip_data/alternating.csv). For five sites at $V=0$ these replays used lift cap 16. Cap 8 gave the same peak and a faster median of .123 s in the [separate lift scan](LIFT.md). At seven interacting sites the ranges were 3.01–3.26 s and 2.27–2.85 s. A alone took median 2.59 s and .338 s. Reconstructing B absorbs much of this S-II-P advantage. Panel c shows separate parameter scans with lines joining the cheapest improvements. The [nine-site measurements](siip_data/scale.csv) are single runs with variable machine load. Their ratios are indicative only. The fitted gate acts on the entire system in this comparison. The S-II-P block implementation also has exponential spatial storage. These data do not establish a scalable runtime advantage.

**Why the new solver helps.** Through 1.2 on seven interacting spins the original S-II-P reached .05459 error at cap 20. A single exact cut already needs rank 25 at time one. An active Hermitian block frame with storage bond 64 and controlled small denominators reduced this to .001210. In a separate alternating A-only profile the median fell from 25.14 s to .280 s. Dropping the denominator floor raised error to .01505. After the [initial spatial trials](SPATIAL.md), a [separate spatial solver](CROSSING.md) reached 0.05154% peak at 65 sites and $V=0$ in 13.69 s median. Its fixed rank failed a five-site interacting control. At five and seven sites both full-width lifts and block S-II-P passed continuous A through time eight.

**Legacy transfer.** The established backends matched on 1,215 scored endpoints. In additional matched six-site tests the opt-in block solver was 2.2–3.9 times faster on SWSSB and S120, and 4.8–7.0 times slower than the Gaussian pump. The previous defaults remain in place. [Case-by-case results and regression figure](legacy/REPORT.md)
