# How much does a 1% trajectory cost?

[Two-page PDF](figures/comparison.pdf) · [Cost curves](figures/costs.png) · [Interacting history](figures/trajectory.png) · [Methods](METHODS.md) · [All 44 settings](data/summary.csv) · [Lowest passing costs](data/best.csv)

**The adaptive lift recovered the interacting weak-bath trajectory.** Its lowest passing median was 0.698 CPU seconds. The fastest passing S-II-P setting took 294.6 seconds. With a larger accuracy margin the lift took 0.914 seconds and finished with a lower peak error than that S-II-P setting.

Under repeated large loss, **only S-II-P met the target**. At bath map 3 even the optimal six-site unitary on the exact input misses by several percent. This gives an accuracy distinction. A relative speed for two successful methods is undefined there.

## Matched four-regime benchmark

These are the lowest median CPU times among the tested settings passing **every** grade. Parentheses give peak guarded global error. The chain has 11 spins, fixed preparation time $\ln 2$, 25 bath maps and four three-spin entangling pulses. Both methods use a 0.001 Frobenius truncation budget per pulse. The $V=0$ pulse still entangles spins.

| $V$ | Per-map $p$ | Large layers at widths 4 / 6 | Adaptive lift | S-II-P | S-II-P / lift CPU |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.000002 | 0 / 0 | 0.0653 s (0.0742%) | 2.305 s (0.0721%) | 35.3× |
| 0 | 0.5 | 5 / 5 | No pass | 0.965 s (0.4998%) | — |
| 0.5 | 0.000002 | 0 / 0 | 0.698 s (0.9962%) | 294.6 s (0.7225%) | 422× |
| 0.5 | 0.5 | 5 / 4 | No pass | 57.96 s (0.4572%) | — |

Seven lift tolerances and four projected work budgets were applied to **each** trajectory. The 19 passing settings received three independent process timings each. The other 25 kept their original attempts, including four rejections. Repeated outputs matched at every event by hash. Conversion, failed proposals, kicks and compression count. Preparation and offline scoring are separate. Some single-threaded workers overlapped. Timing variation and a finite grid limit the precision of these comparisons.

## What changed for the lift?

The [new lift](adaptive.py) chooses the smallest rank satisfying the discarded Schmidt-weight budget on each affected cut. It can grow past 32 and shrink again. Conversion now includes an initial rounding sweep. The fitted unitary still acts on at most six paired sites.

On the interacting weak path all bath CMI loss upper bounds stay below $1.72\times10^{-5}$ nats on the actual windows. The [earlier lift](../noncommuting_drive/README.md) reached 14.67% peak error. At its first miss, the second kick, a single cut of the exact root already requires at least 54 Schmidt values to get below 1%.

[Replaying that kick](data/caps.csv) from one identical incoming adaptive MPO gives 7.746% raw error at cap 32, 1.959% at 48, and 0.473% at 64. The uncapped rule selects bonds 64 and 96 and gives 0.365%. This separates the effect of the cap from changes in the earlier evolution.

| Interacting weak setting | Peak guarded | Peak post-event bond | CPU median | Wall median | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Lift, bath tolerance 0.003 | 0.9962% | 144 | 0.698 s | 0.703 s | 199 MiB |
| Lift, bath tolerance 0.0015 | 0.5070% | 155 | 0.914 s | 0.954 s | 208 MiB |
| S-II-P, short projected solve | 0.7225% | 153 | 294.6 s | 300.6 s | 1,694 MiB |

**Use 0.0015 for the lift on these weak runs** when margin matters. The 0.003 setting passes by only 0.00385 percentage points. At 0.005 the peak reaches 1.69%. The safer 0.0015 choice retains a 322× median CPU advantage with similar peak bond to S-II-P. The short projected solver spent a median 294.46 CPU seconds on bath maps and 0.136 seconds on kicks. Nearly all the extra time went into bath updates. Even comparing the shortest observed CPU time for that S-II-P setting (226.6 s) to the longest for the 0.003 lift (0.745 s) gives a factor above 300.

## Why rank alone cannot fix half mixing

For map 3 on pair $(4,6)$, we optimized over **all** paired unitaries on each of the four covering six-site windows using the exact pre- and post-map roots. Every smaller covering interval embeds in one of them. The best possible pre-compression error is 7.09% at $V=0$ and 9.44% at $V=0.5$. Even allowing 1% inherited error and the largest tested split displacement, the next grade must miss. [Window optima](data/floors.csv) and [derivation](METHODS.md#support-diagnostic) give the bound. The actual lift already misses at map 2. This argument is specific to a single gate of the stated support followed by small truncation.

The four trajectories support a practical dependence on loss **and** representation capacity. They do not establish that CMI loss alone determines runtime, that an arbitrary large-loss map defeats local unitaries, or that the observed speed ratios extend to larger systems.

## Reproduce

From the repository root, run the first command for archive verification or the second for a fresh campaign in a new temporary directory. The fresh run needs several GB of scratch and can take over an hour. See [environment](data/environment.json), [frozen plan](data/plan.json) and [methods](METHODS.md).

```bash
bash transition_tdvp/adaptive_drive/reproduce.sh check
bash transition_tdvp/adaptive_drive/reproduce.sh fresh
```

[Event grades](data/events.csv) · [Individual timings](data/timings.csv) · [Worker logs](data/runs/) · [Offline grades](data/scores/) · [Prior physical loss profiles](../noncommuting_drive/data/reference.csv)
