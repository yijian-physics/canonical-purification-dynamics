# A small CMI loss permits an accurate lift, but does it make it cheaper?

**Both methods resolved the weak bath over 75 sweeps. Projected S-II-P cost less in this implementation.** The lift used only proper subwindows on the two primary tests and had the smaller peak error. This result concerns the nine-spin system, with a full-chain residual estimator, spectral prediction and two-block compression. It does not demonstrate a scalable predictor. See the [vector comparison](figures/comparison.pdf), [tables with ranges](TABLES.md) and [algorithm definitions](METHODS.md).

## The primary test

The common input is the positive principal root at $t=\ln 2$. Every trial must return the conversion and all 300 bath and 74 kick outputs. Each is compared in the full physical space with the independent positive root, including an uncertainty allowance and a $2\times10^{-6}$ guard. There is no sign alignment or renormalization by the observer. Every guarded upper bound must be strictly below 1%.

| V | Maximum loss at widths 4 / 6, nats | Omit, final | Lift peak | S-II-P peak | Lift CPU s | S-II-P CPU s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.912e-5 / 3.774e-5 | 1.5247% | 0.0732% | 0.1425% | 144.0 | 76.0 |
| 0.5 | 5.996e-5 / 4.958e-5 | 1.3294% | 0.0719% | 0.1162% | 260.1 | 79.6 |

Each entry uses $N=9$, $D=75$, $p=7.5\times10^{-6}$. All three trials per method and coupling passed with the same peaks. CPU medians favor S-II-P by factors of 1.90 and 3.27 respectively. Its density controller returned a zero tangent on 263 and 264 baths. The lift carried the discrepancy forward without fitting on 177 and 18 baths respectively, and evaluated additional fits that were rejected. Interactions raised the frequency and expense of the lift corrections. Both methods reached the maximal 256-dimensional center cut at $V=0.5$. The widest accepted lift was seven spins at either coupling. Maximum elementary CMI losses on acted-on supports were $4.84\times10^{-5}$ and $6.05\times10^{-5}$. The uniform schedule permits **zero** adjacent channel merges.

The ratio of final raw error to the omitted-bath distance was 2.53% and 3.09% for the lift, 3.01% and 4.89% for S-II-P. These results resolve a signal that cannot be neglected at the requested tolerance. With every kick preserved, omitting the bath changes the final vector of site magnetizations by $3.844\times10^{-4}$ and $1.412\times10^{-4}$. The lift's distances to the full magnetizations were $5.81\times10^{-6}$ and $2.32\times10^{-5}$. S-II-P's were $6.45\times10^{-6}$ and $4.58\times10^{-6}$. All four are nearer the full physical output than the kick-only control. [Signal figure](figures/signal.png)

### What changed relative to the reviewed experiment?

The reviewed and freshly fetched commits agreed. The parent suite passed all 22 tests. Matched fresh runs with the original 0.001 kick budget reproduced the archived common output hashes. The weak-bath lift first missed at events 221 and 162. The earlier projected solver missed at 228 for $V=0$. At $V=0.5$ it had timed out after 26 events. With 1,200 seconds available it rejected event 56 for numerical reasons after 55 accepted outputs. The center bond had reached 246. Cutting to 128 displaced the incoming state by 1.248% despite small projected indicators. There is no accepted grade at event 56. Exact-input and same-input replays in [the drift analysis](OLD.md) show that small errors began much earlier.

The improvement buys accuracy with extra representation capacity. The earlier failing lifts used 0.77 and 11.30 CPU seconds. The successful lifts cost substantially more. The complete earlier $V=0$ projected run took 129.85 seconds and missed the target. The earlier interacting attempt cost 90.94 seconds through the rejected step. These are costs of failed trials, so ratios to the successful runs would not measure speed at fixed accuracy. All had the same 1,200-second per-job ceiling, 2,050 MiB RSS limit and one BLAS thread. Median RSS on the two weak runs was 169 and 188 MiB for the new lift, 147 and 161 MiB for new S-II-P.

## Strong dissipation and spatial support

| V | Large-loss sweeps at width 4 | Large-loss sweeps at width 6 | Lift peak | S-II-P peak | Whole-chain lift events | Median CPU s, lift / S-II-P |
|---:|---|---|---:|---:|---:|---:|
| 0 | 1–5 | 1–4 | 0.0201% | 0.0156% | 5 | 64.0 / 56.1 |
| 0.5 | 1–4 | 1, 2, 4 | 0.0520% | 0.0343% | 24 | 222.4 / 147.5 |

Here $p=0.5$, $N=9$ and $D=75$. A sweep is flagged if at least one bath loses 0.1 nat or more. Both methods passed all three repeats. Large losses are concentrated early, so this is not a sequence of 75 equally difficult sweeps. The earlier six-site lift missed at event 2 at both couplings. Earlier published S-II-P passed with peaks 0.5010% and 0.2881%. The new lift can bridge the accuracy gap on this small chain, at the cost of access to the entire chain. It did not win on CPU time. [Strong trajectories](figures/half.png)

The [factorized unitary probes](CIRCUIT.md) explain why enlarging support alone can fail. At 11 spins and $V=0.5$, event 3 has an eight-site optimum of about 0.372% on exact input. A shallow depth-six circuit still misses by roughly 23%. A Schmidt circuit with five-site gates comes close to the optimum when supplied the correct target. At event 27, in the fifth sweep, even the ten-site optimum is 1.553%. The whole-chain Schmidt circuit gets down to 0.1004% after compression with an oracle target. At 13 spins and zero coupling a proper subwindow suffices for the sampled early map. Single-map optima and oracle fits cannot be counted as trajectory successes. [Window figure](figures/windows.png)

## What the residual tells us

The preliminary projected pilot followed a wrong weak-mode branch. Its error on the interacting strong prefix rose to about 0.164 at event 6 even though the earlier residual was small. [Pilot logs](data/pilots.csv) show the change after regularizing small mode sums and introducing the one-sided branch term. Final trial states stay Hermitian to numerical precision. The sampled minimum eigenvalue across the 75-sweep tests reached approximately $-2.61\times10^{-5}$. Positive semidefiniteness is not enforced by a density residual.

At the sampled weak-bath checkpoints the compressed defect differed from the true density error by at most $2.81\times10^{-8}$ in Frobenius norm. The projected discrepancy in weakly occupied target modes was at most $1.16\times10^{-8}$. The true signed root error on those modes alone reached $3.25\times10^{-4}$ or less. The defect tracks the physical error accurately yet cannot certify a purification. The finite-step S-II-P corrector used at most 37,762 and 57,196 of the 262,144 real mode coordinates on the two weak paths. Constructing the trial directions still required dense spectral work. The lift's compact orthogonal factors had measured unitarity defects below $3.1\times10^{-14}$ on the 75-sweep paths.

### Temporal control

Merged and sixteen-way split reference roots agreed within $7.61\times10^{-13}$ at all 48 matched boundaries across the two couplings, kicks included. Fixed-partition losses telescope to within $8.45\times10^{-15}$ nats. At $V=0$ the maximum width-four loss falls from $8.770\times10^{-4}$ per group to $6.103\times10^{-5}$ or less per elementary split bath. At $V=0.5$ it falls from $7.913\times10^{-4}$ to $5.294\times10^{-5}$. The grouped loss itself is unchanged. Kicks are tabulated as signed changes separately in [the CMI table](data/cmi.csv). No sum across moving partitions is used as a trajectory CMI change.

Raw stepping passed all 324 outputs at both couplings for each algorithm. It used 178 and 237 CPU seconds for the lift and 79 and 69 seconds for S-II-P. Causal grouped reconstruction also passed, at 296 and 348 seconds for the lift and 242 and 223 for S-II-P. Returning just the 24 physical boundaries cost 27–30 seconds. Grouping therefore helps when only endpoints are required. For these paths use direct stepping when the whole trajectory matters. The 75-sweep runs triggered no half-step retries. At $p=0.4$ the lift accepted 7 of 8 and 7 of 7 refinements, S-II-P 4 of 8 and 7 of 7. The retry mechanism cannot explain the primary improvement. [Matched boundaries](figures/groups.png)

## Ablations and generality

On the interacting 75-sweep weak schedule, removing the propagated defect from the lift led to a miss at event 303 and a 1.2598% peak for 264.6 CPU seconds. Tightening the local thresholds by a factor of four without feedback gave 0.7866% for 314.3 seconds. The first combined trial gave 0.0719% for 254.1 seconds. Keeping feedback with a six-site ceiling passed at 0.4387% but cost 350.4 seconds. At zero coupling the six-site ablation also passed at 0.0929%. Wider fits were helpful without being required for this particular weak test.

The projected solver without feedback also passed the interacting weak test at 0.1070%, but cost 242.1 seconds versus 81.1 for its first combined trial. With fourfold tightening and no feedback, S-II-P reached 0.0263% at a cost of 269.5 seconds. Feedback reduces the cost of meeting 1% here. A single projected iteration was enough for this weak path and took 62.1 seconds. Restricting either method to one iteration on the interacting five-sweep strong path failed immediately. With multiple iterations but restricted lift support, the six-site ceiling missed at event 2 and the eight-site ceiling missed at 17. The general policy therefore retains adaptive iteration and support. These single-trial comparisons identify mechanisms and do not establish a global cost minimum. See [ablation curves](figures/ablation.png) and the [full controls](TABLES.md).

The transfer check changes both preparation and gate sequence. On the seven-spin full-rank product input with a parity-breaking kick, the lift and S-II-P passed all 11 events with peaks 0.0411% and 0.0188% respectively. The omitted-bath error ended at 11.83%. An independent dense evolution supplied all targets. The transfer calculation runs once in each solver process to generate the supplied input before timing. Its memory can contribute to the process RSS.

At 100 sweeps, all four 499-event extensions passed. At $V=0$ the lift and S-II-P peaks were 0.0667% and 0.1033%. At $V=0.5$ they were 0.0492% and 0.0861%. These are independent runs from the prepared state. Their larger initial remaining-event counts tighten the error allocation, so their first 75 sweeps can differ from a job planned for 75 sweeps.

## Five sweeps and the spatial fallback

| N | V | p | Lift | S-II-P |
|---:|---:|---:|---:|---:|
| 9 | 0 | 2e-6 | 0.0597% | 0.0597% |
| 9 | 0.5 | 2e-6 | 0.0545% | 0.0545% |
| 9 | 0 | 0.5 | 0.0620% | 0.0213% |
| 9 | 0.5 | 0.5 | 0.0583% | 0.0247% |
| 11 | 0 | 2e-6 | 0.0742% | 0.0716% |
| 11 | 0.5 | 2e-6 | 0.5070% | 0.7225% in trial 3 |
| 11 | 0 | 0.5 | Miss 2, storage stop after 21 | 0.4998% |
| 11 | 0.5 | 0.5 | Miss 2, storage stop after 8 | 0.4572% |

These are guarded peaks on complete paths or first misses with stop details. At nine spins both weak five-sweep tests took the identity option on every bath. The endpoint observable error is comparable to the entire bath signal. They are weak discriminators of bath tracking. The zero-probability controls isolate coherent compression. For $p=0.4$ peak standard losses still exceed 0.1 nat and all four nine-spin trials pass. [Nine-spin figure](figures/short9.png) · [Eleven-spin figure](figures/short11.png)

Above nine spins the same workspace rule switches to the reviewed spatial algorithms. In the 11-spin interacting weak test the short projected policy completed in 237.83 wall seconds with a 1,200-second allowance. Two attempts under contention stopped at 24 and 25 outputs under the 480-second limit. The third 480-second trial finished all 29 outputs in 155.46 seconds with a 0.7225% guarded peak. All 29 hashes matched the earlier successful run. Only one of the three matched trials finished. The [per-trial stream log](data/stream/summary.csv) preserves their statuses.

The weak lift passed at 63 spins with $V=0$ and at 13 with $V=0.5$, with peaks of 0.0762% and 0.5637%. At $V=0$ strong S-II-P passed at 47 spins with a 0.5027% peak. At 63 it missed at event 11 and hit its budget after 17 outputs. The interacting 13-spin projected attempts ran out of time after 22 weak and 25 strong outputs, all below threshold up to the stops. The inherited strong lift missed at event 2 at every streaming size and subsequently stopped on storage. [Costs and accuracy by size](figures/sizes.png)

## Interpretation

Small single-map CMI loss coexists with an accurate proper-window unitary lift on both cumulative weak tests. Small loss alone does not specify the time needed to predict, fit and compress that lift. Strong dissipation can require nearly global or global support at the desired accuracy, even though later sweeps are cheap. These data do **not** show a reversal in which algorithm is faster as CMI loss increases. Nor do they determine a Markov length from a finite set of windows.

Both methods met the numerical publication criterion on this matrix. The lift retained all earlier five-sweep passes. The 11-spin weak S-II-P repeat shows why completion rates must accompany the best grade.

The most discriminating next test is to replace the full physical defect and spectral predictor with a costed spatial approximation at 11 spins. Repeat the uniform path with a strict proper-window cap and compare the weak-mode defect and global signed error at matched events. That test would separate the spatial cost of prediction from the feasibility of the final unitary.
