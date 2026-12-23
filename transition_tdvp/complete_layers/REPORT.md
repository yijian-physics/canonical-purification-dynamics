# A fast local lift depends on where the information is lost

[Figures](figures/comparison.pdf) · [Methods](METHODS.md) · [All depth results](data/summary.csv) · [Timing pairs](data/pairs.csv) · [Reproduction](REPRODUCE.md)

**A five-site lift passed all 12 unbiased trajectories at 8, 10 and 12 spins.** Its largest guarded root error was 0.291%. At 8 and 10, spatial S-II-P used **2.01 to 6.63 times as much CPU time** for the same twenty layers. At parity bias 0.9 every tested lift missed on the first map. Even the optimal unitary leaving out one spin had over 27% error. S-II-P passed all 24 small-ring trajectories, with worst error 0.661%. There is no common-pass speed ratio in the biased cases.

## Four regimes

The table gives **ten-spin** peaks over every channel through layer 20. Loss is in nats, with two buffer spins on each side. Errors are percentages, including the input, conversion, reference radius and numerical guard. L uses three sites in A and four in B. W uses five sites, with B's extra site on the left. A visits 200 single sites. B visits 100 ordered pairs in alternating matchings.

| $J$ | $\eta$ | Bath | Max loss | L error | W error | S-II-P error | Outcome at 1% |
|---:|---:|:---:|---:|---:|---:|---:|---|
| 0 | 0 | A | $1.0\times10^{-14}$ | 0.00023 | 0.00023 | 0.0360 | All pass |
| 0 | 0 | B | $2.25\times10^{-7}$ | 0.176 | 0.137 | 0.526 | All pass |
| 0.5 | 0 | A | $8.53\times10^{-7}$ | 0.202 | 0.177 | 0.313 | All pass |
| 0.5 | 0 | B | $1.34\times10^{-5}$ | **1.121** | 0.244 | 0.536 | W and S-II-P pass |
| 0 | 0.9 | A | 0.3566 | 60.73 | 55.46 | 0.194 | Only S-II-P passes |
| 0 | 0.9 | B | 0.3566 | 61.23 | 55.63 | 0.528 | Only S-II-P passes |
| 0.5 | 0.9 | A | 0.3624 | 63.54 | 55.43 | 0.351 | Only S-II-P passes |
| 0.5 | 0.9 | B | 0.3765 | 55.63 | 55.37 | 0.499 | Only S-II-P passes |

$J$ describes the preparation. Even at $J=0$ the biased input has a global correlation, and B can create additional tensor complexity. Across all 3,600 exact physical updates at 8–12 spins, **every unbiased primary loss was small**. Every biased trajectory had exactly one large primary loss at map 1, six intermediate losses at maps 2–7, then only small losses. These circuits test an initial obstruction. Sustained large loss remains open. [Layer counts](data/layers.csv) · [Reference checks](REFERENCE.md)

## Why the lift missed

![Placement, accumulated error and a replay at map 92](figures/drift_B.png)

**With bias**, the [polar scans](OPTIMA.md) minimize global error over all doubled-window unitaries. Every support containing the active sites that omits a spectator lies inside one tested $N-1$ window. The minimum across those windows ranges from 27.013% to 29.583% at 8–12 spins. At $J=0$ the [larger-ring calculation](LARGE.md) gives 27.017% at 16, 24 and 32 spins, starting at MPO bond two. This establishes a spatial obstruction for **one unitary on the incoming root**. The lower bound comes from the overlaps. Loss alone does not prove it, and a sequence of gates is a different optimization problem.

**Without bias**, the interacting pair bath exposes a different failure. Width four first missed at map 92 of 100 at ten spins and map 103 of 120 at twelve. On map 92 the width-six loss was $5.40\times10^{-6}$, while the actual width-four loss was $2.45\times10^{-4}$. The optimal four-site error was only 0.0279%. Starting from the exact incoming root, the fitted update gave 0.0680% before splitting and 0.0759% afterward. On the continuing trajectory it gave 1.0023% and 1.0017%. The path had accumulated error before the last split. Putting the extra site on the left or right gave 0.244% and 0.972% peak guarded errors, respectively. Only the left placement kept the actual five-site loss small throughout.

The [eight-spin pilot replay](data/pilot.csv) reproduced 1.8776% untruncated at width four and 0.3643% at width five on the left. With the specified adaptive splits the raw peaks became 0.9348% and 0.1828%. Compression changes later fits. It improved the instantaneous four-site error on just 39 of 80 maps. This example gives no general reason to loosen truncation.

## What the speed comparisons establish

Median CPU seconds for three strictly alternating runs at zero bias are below. Each ratio divides S-II-P time by the five-site time. The asterisk marks a missed target. We retain that timing for diagnosis.

| Bath | $N$ | $J$ | L | W | S-II-P | S-II-P / W |
|:---:|---:|---:|---:|---:|---:|---:|
| A | 8 | 0 | 0.257 | 1.017 | 4.276 | 4.21 |
| A | 8 | 0.5 | 0.443 | 1.703 | 8.139 | 4.78 |
| B | 8 | 0 | 0.353 | 0.804 | 3.326 | 4.14 |
| B | 8 | 0.5 | 1.049 | 1.511 | 10.016 | 6.63 |
| A | 10 | 0 | 0.397 | 1.360 | 2.731 | 2.01 |
| A | 10 | 0.5 | 0.743 | 2.690 | 7.947 | 2.95 |
| B | 10 | 0 | 0.542 | 1.327 | 3.110 | 2.34 |
| B | 10 | 0.5 | 4.318* | 5.742 | 33.342 | 5.81 |

For interacting B at ten spins W used 57.4 ms per channel or 287 ms per layer. S-II-P used 333 ms or 1.667 s. The ten closing channels consumed 1.28 and 9.22 CPU seconds respectively. W had peak output/working bonds 46/82 and S-II-P 92/100. W's peak $Z_0$ error was $8.21\times10^{-5}$ and parity error $2.56\times10^{-8}$. Omitting the bath gave 32.33% root error at the endpoint. [Timing ranges](data/timings.csv) · [Event diagnostics](data/events.csv.gz)

S-II-P cost rose with tensor complexity in these examples. In B at ten spins the unbiased projected working bond rose from 39 to 100 as $J$ increased, and matrix-vector products rose from 339 to 906. The corresponding biased working bonds were 42 and 107. High initial loss alone did little to predict this cost. Working bond, iteration count, routing and implementation overhead all matter.

## Coverage and limits

- **8 and 10** completed all requested maps, both placements and all depths. Independent grading covered each output. The 72 ordered timing runs reproduced the initial tensor hashes at every map. Other jobs could share the host. Wall times and rankings across sizes depend on load and implementation.
- **12** completed 18 of 24 main runs. Six lifts stopped at workspace guards after already missing on map 1. The narrow and wide counts were 6 and 5 of 240 for biased interacting A, 15 and 12 of 120 for biased $J=0$ B, and 3 and 3 of 120 for biased interacting B. All emitted outputs were graded. [Failure records](data/failures.csv)
- **16, 24 and 32** each had four depth-20 passes, six completed but incompletely graded paths and fourteen resource stops. A at $J=0$ passed for all methods without bias and for S-II-P with bias. B at $J=0$ has independent targets through one unbiased matching or one biased map. At $J=0.5$ only the prepared input has independent coverage. No larger interacting trajectory has a certified grade.

Input errors were below $8.22\times10^{-6}$ through twelve spins. The larger preparation uncertainty was estimated at most $2.41\times10^{-5}$. The independent small-ring observer verified the $-1/64$ channel commutator coefficient for B. Reversing the first two layers changed A by zero and B by $0.000409$ to $0.00670$ in density Frobenius norm. These tests support a finite-size advantage at small loss on an adequate window and a support obstruction at the initial biased step. They leave asymptotic scaling and generic sustained noncommuting dynamics unresolved.
