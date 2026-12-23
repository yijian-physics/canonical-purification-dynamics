# Canonical purification across lengths and depths

[13-page vector comparison](figures/comparison.pdf) · [All PNGs](figures/) · [Prefix results](summary.csv) · [Per-map data](per_map.csv) · [Reproduce](METHODS.md)

**A small physical CMI loss per update does not guarantee 1% global accuracy for either implementation.** The clearest test keeps both the preparation and final density fixed. At 11 spins, $V=0.5$, $t=0.01$, dividing one weak layer into 20 changes the final lift error from 0.136% to 1.443% and the S-II-P error from 0.088% to 6.213%. Every map in that 20-layer path has small loss at widths four, six and the actual lift window.

Conversely, S-II-P passes all 30 maps of the 13-spin interacting half-mixing test despite a four-site loss of 0.265 nats. The same solver misses at map 21 on an 11-spin weak path whose **summed** four-site loss, including uncertainty, is only $9.03\times10^{-5}$ nats. This measures numerical error under two fixed algorithms. It does not give an impossibility result for local approximations or a complexity theorem about Markov length.

![Weak channels at increasing size and depth](figures/small-loss.png)

## Same density, different paths

Here $p_\star=1-e^{-0.01}$ and $q_D=[1-(1-2p_\star)^{1/D}]/2$. Each layer contains five sequential maps. Columns report final raw signed-root error in percent and the first guarded miss by global bath map. A dash means the full trajectory passed. The reference checks the endpoint independently of the two solvers.

| Layers | Maps | Peak four-site loss (nats) | Lift final | S-II-P final | First miss, lift / S-II-P |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 0.0000605 | 0.136% | 0.088% | — / — |
| 2 | 10 | 0.000427 | 0.731% | 1.460% | — / 8 |
| 5 | 25 | 0.000203 | 1.164% | 3.510% | 23 / 10 |
| 10 | 50 | 0.000106 | 1.371% | 4.906% | 38 / 12 |
| 20 | 100 | 0.0000541 | 1.443% | 6.213% | 68 / 16 |

At the matched intermediate probability $p_{\rm eff}=0.005000084$, five of ten layers give 0.657% and 2.629%, while ten of twenty give 0.732% and 3.730%. At depth 20 the six-site and actual-window peaks are $1.20\times10^{-5}$ and $5.08\times10^{-5}$ nats. The four-site sum reaches 0.002006 nats. It combines different windows and has no interpretation as a single CMI difference.

**The five-way reversal survives the input check.** Changing the export tolerance among $2\times10^{-4},2\times10^{-5},2\times10^{-6},2\times10^{-7}$ leaves both first misses and the displayed final errors unchanged. All 25 lift updates use five sites. Through map 10 the peaks are $9.52\times10^{-5}$ at width four and $8.11\times10^{-5}$ on the actual support. The six-site loss stays small throughout.

[Split overview](figures/split.png) · [Matched intermediate probabilities](figures/endpoints.png) · [Depth dependence](figures/depth.png)

## Why the weak trajectory fails

All 25 [fresh one-map restarts](RESTART.md) pass for both methods. At map 6, the first revisit, S-II-P has zero incoming trim shift. Its fresh predictor is already 2.599% away. One correction reduces the relative local density residual to 0.071%, leaving 0.405% global root error. At map 10 the fresh and propagated errors are 0.415% and 1.027%. Between successive visits to the same site in layers 3–5, the fresh error cosines exceed 0.989 for lift and 0.994 for S-II-P. The aligned errors support coherent accumulation.

Tighter incoming S-II-P trimming alone gives 3.715% peak error. Tighter relative and absolute linear solves give 2.991% and 2.989%. Requiring the second correction via the local threshold gives 0.330%. One global policy scale of 0.2 gives 0.091% here. The separate, predeclared depth policy passes 12 of 15 held-out paths. It still misses the 13-site repeated weak bath, 9-site interacting late split and 9-site driven early zero-coupling case. None of the single lift changes fixes this split. These probes do not establish a universal remedy.

[Diagnostics](figures/diagnosis.png) · [All 76 restart rows](restart.csv) · [Settings](variants.py)

## Size, loss and drive

- **Original weak bath.** At 11 interacting spins the five layer-wise four-site maxima are 0.00006049, 0.00136458, 0.00198291, 0.00246925 and 0.00286676 nats. Lift and S-II-P first miss at maps 8 and 18, ending at 5.407% and 1.735%. At 13 spins they miss at maps 9 and 17 and end at 6.601% and 2.751%. Only the first layer stays uniformly small at width four.
- **Uniformly weak bath.** At fixed $q=0.00025$, $V=0.5$, $t=0.01$, the lift passes five layers at every tested size from 9 to 65. At 65 spins its guarded peak is 0.725% over 160 maps. S-II-P first misses at 69 and peaks at 3.292% guarded. Every four-site loss is below $1.19\times10^{-5}$ including uncertainty. The 17-site S-II-P grade at map 27 is inconclusive, followed by a definite miss at 28.
- **Interaction check.** The archived nine-spin root distances between couplings are 0.000303 early and 0.419828 late. At 11 spins and fixed $q=0.0001$, early S-II-P passes both couplings. Late S-II-P peaks at 0.355% for $V=0$ and 1.169% for $V=0.5$. The late interacting input needs weaker maps to enter the small-loss band. At $q=0.00004$ both methods pass 25 maps with peak four-site loss 0.0000770 and sum 0.001147. At $q=0.000002$ both pass and the four-site sum is below 0.000059 including uncertainty. The lift then uses three sites.
- **Half mixing.** The exact undriven state is fixed after layer one. Later maps have exactly zero loss. On 11 interacting spins the lift already misses on map 2 with a fresh error above 23%. From layer one to layer five its propagated error changes from 24.918% to 23.567%. S-II-P changes from 0.305% to 0.315%. For $p_\star=0.49$ in five layers all four 11-spin S-II-P runs pass, including the interacting late case with 0.678% peak. All four lifts miss.
- **Driven control.** Even-site rotations change the late interacting 11-spin density by 0.0794 on the first rotation and the next bath changes it by 0.0408. The rotations preserve CMI. With continuing dynamics S-II-P peaks at 0.468% and the lift at 37.509%. This protocol has no assumed projection identity or dimer classification.

[Archive](figures/archive.png) · [Repeated](figures/repeat.png) · [Size](figures/size.png) · [Near crossing](figures/near.png) · [Weak grid](figures/weak.png) · [Peak and summed loss](figures/loss.png) · [Driven](figures/driven.png) · [Drift control](figures/drift.png)

## Cost at the same 1% requirement

Four serial cold pairs per row, alternating lead method. These are medians of solver wall seconds through the indicated jointly passing map. Common preparation, input loading, grading and plots are excluded. Ratios are medians of paired ratios. See [serial costs and CPU](serial.csv) and [all qualifying prefixes under shared load](matched.csv).

| Path | Map | Lift (s) | S-II-P (s) | S-II-P / lift |
|---|---:|---:|---:|---:|
| 9a, original | 4 | 0.139 | 0.244 | 1.77 |
| 11c, five-way split | 9 | 0.075 | 0.104 | 1.38 |
| 11c, q = 0.0001 | 25 | 0.153 | 0.283 | 1.85 |
| 11d, q = 0.0001 | 5 | 1.148 | 4.347 | 3.79 |

The lift costs less on these four prefixes. This comparison does not determine costs where one method fails. Four preparations are paired through five original layers at 9, 11 and 13 spins. Only the two early cases and late $V=0$ have long-chain observers here. On the original bath, the 65-spin S-II-P runs hit 180 seconds after 76, 18 and 76 maps in cases a, b and c. All three had already missed. No complete five-layer result is claimed for these arms.

[Completion and stopping reasons](completion.csv) · [Numerical conventions, scope and commands](METHODS.md) · [Configuration and hashes](manifest.json)
