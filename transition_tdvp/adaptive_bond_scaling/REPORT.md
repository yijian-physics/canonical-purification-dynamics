# Does small CMI loss make the local lift faster at fixed accuracy?

[Figures](figures/comparison.pdf) · [Methods](METHODS.md) · [Data](data/) · [Reproduction](REPRODUCE.md)

**The speed advantage was large on the original weak paths. It did not carry over to the tests that required resolving the bath.** For instance, on 63 spins the five-sweep weak lift took 0.430 CPU seconds and published S-II-P took 47.318 seconds. Both passed. Omitting the baths entirely gave only 0.0769% final error. On the 75-sweep test at zero coupling the omitted-bath error was 1.525%. Neither algorithm kept its global error below 1%.

The strongest evidence for S-II-P comes from **repeated large loss**. The six-site lift missed on the second map. S-II-P completed accurate five-sweep trajectories through 47 spins at zero coupling and 11 spins with interacting preparation. Its 63-spin strong trajectory missed in the first sweep. Timings here are finite, machine-dependent measurements. They do not establish asymptotic complexity or a universal algorithm ordering.

## 1. When the bath matters

Start with the same physical principal root. Apply all kicks in both observers and omit only the baths in the control. Each row below compares solver outputs to the **full** root at every event. Errors are guarded peaks in percent, except that omission is the raw final control distance. The allowance for omission is 0.00004 percentage points. Parentheses give the first failed event or the last accepted event before a stop.

| Nine spins | V | Largest four- or six-site loss, nats | Omitted | Lift | Published S-II-P |
|---|---:|---:|---:|---:|---:|
| 75 sweeps, uniform | 0 | 0.00005912 | 1.525% | 1.493% (221) | 1.434% (228) |
| 75 sweeps, uniform | 0.5 | 0.00005997 | 1.329% | 1.545% (162) | stop (26) |
| 5 sweeps, split | 0 | 0.00006103 | 1.777% | 1.654% (234) | 1.263% (283) |
| 5 sweeps, split | 0.5 | 0.00005294 | 1.348% | 1.421% (241) | stop (47) |
| 5 sweeps, merged | 0 | 0.0008770 | 1.777% | 1.424% (22) | **0.415%** |
| 5 sweeps, merged | 0.5 | 0.0007914 | 1.348% | 1.170% (22) | **0.459%** |

All 300 uniform baths and all 320 split baths at each coupling satisfied the small-loss criterion at both widths. Omission crossed 1% with allowance at events 217 and 282 on the uniform paths, and 225 and 277 on the split paths. The merged controls exceed the small-loss limit. The actual three- and four-site lift windows on the 75-sweep paths had peak loss upper bounds of 0.00006531 and 0.00006050 nats. In contrast, the largest absolute four-site kick changes on the central partition reached 0.384 and 0.358 nats. Event indices include kicks. The [loss counts](data/layers.csv) use baths only.

![Seventy-five sweeps and both signed errors](figures/page-4.png)

At zero coupling the common accurate uniform prefix ended at event 220. The lift used 0.620 CPU seconds through that event and S-II-P used 160.559. There is no full-run ratio. With interaction the corresponding prefix ended at 26, before a measurable cumulative effect at 1%. This leaves S-II-P accuracy later in that run unresolved.

**The merged and split experiments have identical exact endpoints.** Each merged map has probability 0.000125. Sixteen substeps with the same net probability lowered the peak single-step loss by more than an order of magnitude. Across all groups the largest local density equality residual was below $5\times10^{-16}$. The largest root difference between independent schedules at matched endpoints, including kicks, was below $8\times10^{-13}$. Published S-II-P passed both merged paths at median costs of 24.42 and 59.33 CPU seconds. Its split zero-coupling path missed after 282 accurate events. Subdividing the exposure changes both the apparent per-step loss and how often a numerical approximation is applied.

![Same endpoints at two temporal resolutions](figures/page-5.png)

The reference-only extension selected 100 sweeps at both couplings. The final omitted errors reached 1.909% and 1.662%. The transfer lift peaked at 1.863% and 1.838%. The one-iteration S-II-P probes exhausted the timer after crossing the error threshold. At 75 sweeps tightening the lift bath budget from 0.0015 to 0.00003 barely changed the zero-coupling peak and reduced the interacting peak to 1.330%. Tightening projected compression and the kick budget in the two-iteration variant still gave 1.447% at zero coupling.

### Where the error came from

At the first uniform lift misses, the incoming errors were **0.9964%** and **0.9926%**. The optimum on each selected window with exact input was only 0.0038% and 0.0203%. With the actual incoming state the best local-unitary residual was already 0.8919% and 0.9883%. The final split moved the state by 0.00065% and 0.0834%. In the first case the observed error exceeds the incoming optimum plus the split displacement by at least 0.110 percentage points, showing an additional fitting gap. In the second case the displacement bound alone leaves this attribution unresolved.

Published S-II-P entered event 228 at zero coupling with 0.9966% error. There was no incoming trim at that event. Its logged retraction was 0.0102% and the final guarded error at that event was about 1.009%. These diagnostics show why checking single-map feasibility alone misses the accumulation problem. See the [counterfactuals](data/diagnostics.json) and [event records](data/events.csv.gz). Individual displacements can reinforce or cancel one another.

## 2. How much support is necessary?

For each bath the oracle minimizes the distance over **all** doubled-window unitaries, with exact incoming and outgoing roots. It chooses the smallest passing contiguous support and its best position. This calculation does not construct the fitted gate or predict the trajectory cost.

![Support versus size and sweep](figures/page-1.png)

- At $V=0,p=0.5$ the first-sweep worst widths at 1% were 7 at $N=11$, 9 at 15, and 10 at 19, 23, 31, 47, 63 and 99. At 99 spins the widths rose to 13 and 15 for 0.3% and 0.1%. Equal allocation $0.01/M$ needed 21, 23 and 24 for depths 5, 10 and 20. [First-sweep details](DIMER.md)
- Across five driven sweeps the strong zero-coupling plateau shifts to **11 sites**. For the scanned sizes from 11 through 63 the worst widths in sweeps 2–5 were 5, 7, 7 and 11. At $N=11$ the fifth-sweep map at $j=4$ has a width-ten floor of 4.146% at zero coupling and 1.553% at interacting preparation. Both require the full chain at 1%. The zero-coupling extension follows from the seam argument in [the driven scan](WINDOWS.md), checked with [independent block contractions](LARGE.md). No interacting plateau follows from it.
- At $N=11$, map 3, the best width-six strong floors were 7.093% and 9.439%. Spatial capacity matters even with unlimited bond dimension. At $N=13,V=0.5$ the [three-site check](THIRTEEN.md) resolves 16 strong maps at width three and bounds 14 between four and thirteen. A six-site limitation is a statement about a particular support restriction.
- At the original weak probability, three sites suffice at 1%, 0.3% and 0.1% throughout the five-sweep zero-coupling size scan. Equal allocation raises the worst width to eight at 63 spins. At 13 interacting spins all 30 weak maps pass even the equal allocation with width three. At nine spins the uniform 75-sweep trajectories require at most three sites at 0.1%, yet up to seven at $0.01/300$. The transfer lift did not enforce that tighter local goal.

## 3. Global accuracy and cost

The table gives the largest independently graded **passing** sizes at each tested depth for the primary edge schedule, using any tested policy at the common 0.001 kick tolerance. A dash means no pass among attempted configurations. Depths 10 and 20 were attempted only at 9 and 11. A resource stop does not prove inaccuracy. These entries describe coverage, not maximum possible sizes.

| Regime | Lift D=5 | D=10 | D=20 | S-II-P D=5 | D=10 | D=20 |
|---|---:|---:|---:|---:|---:|---:|
| V=0, weak | 63 | 11 | 11 | 63 | 11 | 11 |
| V=0, strong | — | — | — | 47 | 11 | 11 |
| V=0.5, weak | 13 | 9 | 9 | 11 | — | — |
| V=0.5, strong | — | — | — | 11 | — | — |

The interacting weak S-II-P pass at 11 used the short policy. The transfer S-II-P policy completed nine sites. At 13 sites it accepted eight weak events and two strong events before the 65-second stop. The interacting lift passed five sweeps at 13 with a 0.564% peak, a post-event bond of 155 and a median cost of 0.690 CPU seconds. At $N=11,D=10,20$ it reached bond 289 at event 48 and hit the separate storage stop while still accurate.

![CPU and peak memory](figures/page-2.png)

### Transfer policy and cheapest tested pass

CPU seconds below are medians of passing repetitions. Each number in these examples uses three timings. The [comparison file](data/pairs.csv) distinguishes the transfer pair, cheapest tested passing settings where available, and the two historical setting pairs. The search was finite and uneven. It cannot establish an absolute minimum.

| N, V, D | Transfer lift | Transfer S-II-P | CPU ratio | Peak stored bonds after updates, lift / S-II-P |
|---|---:|---:|---:|---:|
| 9, 0, 5 | 0.094 | 16.817 | 179× | 16 / 16 |
| 9, 0.5, 5 | 0.467 | 59.917 | 128× | 153 / 150 |
| 11, 0, 5 | 0.067 | 4.446 | 65.9× | 16 / 16 |
| 13, 0, 5 | 0.109 | 6.489 | 59.6× | 16 / 16 |
| 23, 0, 5 | 0.178 | 11.316 | 63.5× | 16 / 16 |
| 63, 0, 5 | 0.430 | 47.318 | 110× | 16 / 16 |
| 11, 0, 20 | 0.408 | 27.871 | 68.3× | 16 / 16 |

The 63-spin weak RSS medians were 73.4 and 71.8 MiB. The small stored bonds explain why a fast lift need not save memory. At nine interacting spins the corresponding RSS values were 108 and 165 MiB. Machine load and input representation varied. In particular the nine-spin zero-coupling input has bond 107 before compression versus four at eleven, so the times need not be monotone in length. At eleven spins, the two original weak omission errors were 0.0746% and 0.0479%, well below the 0.7071% analytic ceiling.

### Rechecking the 11-spin result

The seven interacting weak bath budgets reproduced the archived state hashes at every event. In ascending order from 0.00003 to 0.012 the guarded peaks were 0.1601%, 0.2306%, **0.5070%**, **0.9962%**, 1.6896%, 2.7302% and 4.0558%. The 0.003 pass has little room to spare. Replaying the [original cap-32 implementation](data/cap_control.json) gave 0.272% before event 12 and 7.744% after it. Applying the same second kick to one adaptive incoming state with ceilings 32, 64 and the physical maximum gave raw errors 7.746%, 0.473% and 0.365%. This isolates coherent compression from the earlier bath errors.

The historical zero-coupling pair retested at **41.3×** (previously 35.3×). With interaction, all three initial short S-II-P attempts hit 480 seconds under concurrent load. Three further alternating pairs with less competition completed with identical output hashes. Lift CPU ranged from 0.379 to 0.381 seconds, S-II-P from 137.8 to 144.2. The median ratio was **376.8×** (previously 422×). Median wall times were 0.381 and 146.1 seconds. Median RSS was 191 and 1,728 MiB. These ratios use common successful repetitions. The cheapest-policy aggregate instead uses all passing times for each policy and therefore has a different denominator. The stopped trials remain in [the timing archive](data/timing.csv).

### Strong baths and controls

S-II-P at 47 spins and zero coupling sustained five sweeps at 0.503% peak, 20.57 CPU seconds (19.36–29.06), 81 MiB and bond 19. The four-site counts of large bath losses were 21, 1, 1, 1 and 1. At 63 spins S-II-P first missed on map 11, climbing to 1.628% over 15 accepted outputs before a 180-second stop. The 11-spin interacting strong run passed at 0.457%, 25.92 CPU seconds (25.20–28.26), 838 MiB and bond 101. Four-site large-loss counts were 3, 1, 1, 1 and 1, versus 2, 1, 0, 1 and 1 at six sites.

![Four regimes at nine spins](figures/page-3.png)

At nine spins both methods passed the zero-bath controls. With $p=0.4$ the lift again missed at event 2. Published S-II-P passed at zero coupling and stopped after 22 accurate interacting events. Moving the four anchors to 4, 6, 8 and 10 at $N=19$ gave 39 directly observed events before the reference needed six coupled dimers. A conservative omission envelope certified both weak paths through event 49 with guarded upper bounds 0.954% and 0.971%. The strong S-II-P control is graded only through 39 events. Its final ten are ungraded. The limitation comes from the observer.

**Interpretation.** The local support result and the trajectory result answer different questions. A small optimum allows a gate to exist on an exact input. The evolution still has to find it from approximate tensors and preserve many small changes. The uniform and split controls show why CMI loss per call alone cannot identify the more efficient solver at a fixed global tolerance.
