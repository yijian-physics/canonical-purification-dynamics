# Suppressing accumulated error in canonical purification

[Eight-page vector report](figures/comparison.pdf) · [320 dpi panels](figures/) · [All trajectories and costs](comparison.csv) · [Protocol and reproduction](METHODS.md) · [Per-map results](per_map.csv) · [Predictor-only and additional paths](economy_events.csv)

**Both opt-in methods extend the accurate prefix.** On 99 planned schedules, the adaptive unitary lift passed 61 compared with 43 for the published lift. For projected S-II-P, changing the weak predictor while keeping the original tolerances gave 97 passes compared with 46 for the default. These two choices preserved every pass of their respective defaults. All decisions use the same settings across the suite. Each pass requires a strict guarded distance below 1% at the common input, conversion, every bath map and every rotation.

## What changed

- **Lift.** Use an independent local density check to choose between the direct prediction and an estimate from overlapping environments. Enlarge the gate to six sites when a measured fit gap persists. The split cap stays 32 with at most 20 exterior directions. On the 11-site five-way split, checked contexts alone peaked at 1.149%, widening alone at 0.238%, and their combination at 0.151%. Transported feedback gave no convincing further gain and stays off. The price is substantial. On the accurate common prefix of 67 maps in the twenty-way split, the adaptive lift cost 9.73 times the original CPU. [Equations and fit tests](LIFT.md)
- **Projected S-II-P.** Estimate the starting amplitude from the overlap of the current root with its conjugate under the supplied involution. Occupied directions need a smaller response than a new null direction. The projected midpoint solve still runs on every map. The **seed-only** setting is the economical choice on this suite. The **full** setting adds a conservative linear error budget, residual checks and bounded retries. It often improves accuracy and can recover a masked null mode. It also timed out on three high-rank weak paths. [Equations](SIIP.md) · [Ablations](SIIP_RESULTS.md)

The full candidate was frozen for the primary campaign. After seeing its resource stops we extended the already frozen seed-only ablation to the entire suite, then compared all policies on four additional nonuniform paths. The seed-only recommendation is a follow-up finding. There was no parameter retuning or selection between algorithms by case. See [study chronology](METHODS.md).

| Method | Complete | Guarded passes out of 99 | Prior test set out of 15 | New passes outside development vs own default |
|---|---:|---:|---:|---:|
| Published lift | 99 | 43 | 3 | — |
| Adaptive lift | 99 | 61 | 8 | 17 |
| Default S-II-P | 98 | 46 | 5 | — |
| Prior depth rule | 84 | 72 | 12 | — |
| Full S-II-P | 95 | 94 | 15 | 48 |
| Seed only | 98 | 97 | 15 | 49 |

The [paired comparisons](transitions.csv) show lower raw peaks **and** longer accurate prefixes on 27 nondevelopment paths for the lift, 48 for full S-II-P and 49 for seed only. This count requires both runs to finish and the old run to miss. Schedules include related sizes, depths and stationary controls. Counts describe this matrix and carry no independence assumption.

## Fixed weak endpoint

Peak **raw** signed-root error in percent at $V=0.5$, $t=0.01$ and $p_\star=1-\exp(-0.01)$. Every new entry in this table passes the guarded test.

| Spins | Layers | Maps | Lift | Adaptive lift | S-II-P | Depth rule | Full | Seed only |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 20 | 80 | 1.051 | 0.094 | 5.494 | 1.399 | 0.0119 | 0.0241 |
| 11 | 5 | 25 | 1.178 | 0.151 | 3.510 | 0.912 | 0.0170 | 0.0303 |
| 11 | 20 | 100 | 1.447 | 0.153 | 6.213 | 2.106 | 0.0099 | 0.0237 |
| 13 | 5 | 30 | 1.418 | 0.193 | 3.885 | 1.183 | 0.0168 | 0.0315 |

On the 100-map trajectory the original lift first missed at map 68, default S-II-P at 16 and the prior depth rule at 56. Dividing the channel more finely changes the repeated numerical error even at fixed physics. [Matched effective probabilities](figures/depth.png)

**Why a cold update can mislead.** On the 25-map trajectory both lift versions had the same 0.1554% worst fresh error. On nine maps the adaptive lift used a different window on propagated inputs. The live peak dropped nearly eightfold. For S-II-P the map-6 fresh predictor error fell from 2.599% to 0.0976%. Even with a median same-pair cosine of 0.99990 on sampled late and early twenty-way revisits from layer three, the seed-only increments were small enough to pass. [Offline analysis](RESTARTS.md) · [Cold probes](restart.csv) · [Seed-only probes](seed_restart.csv)

## Cost of meeting 1%

Median process CPU seconds from four alternating cold runs, with median wall seconds in parentheses. A dagger marks a failed path. Only jointly passing prefixes enter ratios.

| Method | 25 maps | 100 maps | 100-map peak RSS, MiB |
|---|---:|---:|---:|
| Published lift | 0.246 (0.246) † | 0.767 (0.769) † | 82 |
| Adaptive lift | 2.141 (2.142) | 7.632 (7.736) | 321 |
| Default S-II-P | 0.310 (0.310) † | 1.238 (1.272) † | 74 |
| Prior depth rule | 0.940 (0.940) | 4.883 (4.927) † | 83 |
| Full S-II-P | 0.391 (0.391) | 1.660 (1.664) | 74 |
| Seed only | 0.344 (0.344) | 1.355 (1.365) | 74 |

Seed only used 36.3% of depth-rule CPU on the jointly passing 25-map path and 28.9% through map 55 of the 100-map path. At two CPU seconds on the latter, the accurate map counts were 67 for the original lift, 27 for the adaptive lift, 15 for default S-II-P, 46 for the depth rule and 100 for both occupancy variants. The adaptive lift buys accuracy at the expense of throughput. [Costs](cost.csv) · [Fixed budget](fixed_cost.csv) · [Paired ratios](matched.csv) · [Seed-only ratios](seed_matched.csv)

## Four physical regimes

Five original sweeps at $N=11$. Both occupancy variants have identical outputs to default S-II-P in the two half-mixing columns. These are retained successes of the inherited large-exposure solver. Entries are peak raw percentages.

| V | Preparation t | q | Published → adaptive lift | Default → seed only / full S-II-P |
|---:|---:|---:|---|---|
| 0 | 0.01 | 0.00995017 | 5.527 → 1.296, misses map 22 | 1.734 → 0.0767 / 0.0615 |
| 0.5 | 0.01 | 0.00995017 | 5.527 → 1.296, misses map 22 | 1.735 → 0.0764 / 0.0615 |
| 0 | 0.693147 | 0.5 | 34.278 → 17.097, misses map 2 | 0.0541 → 0.0541 / 0.0541 |
| 0.5 | 0.693147 | 0.5 | 37.509 → 33.724, misses map 2 | 0.3409 → 0.3409 / 0.3409 |

The two early preparations are very similar. At both couplings the adaptive lift passes the original repeat at 9 spins but misses at 11 and 13. At 9 interacting spins and half mixing, map 2 alone has 23.624% fresh lift error, still 14.269% after improvement. The later stationary targets expose drift. They cannot erase this miss. S-II-P retained 0.546% at 13 interacting spins and 0.468% for 11 driven interacting spins. [Original](figures/repeat.png) · [Driven](figures/driven.png) · [Approach to half mixing](figures/crossing.png) · [Thirteen spins](figures/larger.png)

**Measured CMI loss.** On the adaptive lift's own windows, all 53 uniformly small paths passed, eight of 22 intermediate paths passed and none of 24 large paths passed. The published lift missed eight small-loss paths. Common six-site windows give 55/55, 6/21 and 0/23 for the adaptive lift, versus 55/55, 20/21 and 22/23 for seed-only S-II-P. There were no ambiguous full-path loss classifications for these comparisons. Small loss is useful evidence of feasibility. It gives no error guarantee for a particular numerical procedure. At $N=65$, $V=0.5$, $q=0.00025$ the guarded lift peak fell from 0.725% to 0.164% across 160 maps, using width six on 154. The seed-only peak was 0.0348% guarded. [Size scaling](figures/length.png)

**Transfer and limits.** On a separate seven-spin full-rank Gibbs state the two overlapping channels differ by 0.001065 in Frobenius norm under order reversal. The adaptive lift turned 2.279% into 0.640% on the active path. Seed only turned 1.649% into 0.274% on the weak path. The shuffled late path still defeated the lift. Both recommended policies passed all four additional paths. All three prior depth-rule misses (`s9d-5`, `z9a`, `r13c`) pass with either occupancy variant.

Both S-II-P variants miss the 80-map approach to 0.49 at map 5, peaking at 2.184%. The prior depth rule passes that path at 0.195%. At 65 spins and half mixing the undriven decoupled S-II-P path misses at map 11 and stops on budget. The 33-spin counterpart passes. Full S-II-P lost two previous passes to timeouts at $q=0.00004$ and $0.000002$ on the late interacting 11-spin input. Seed only passed both, but on a synthetic four-spin partially occupied input it safely rejected a step that the full retry recovered. No universal accuracy or complexity claim follows. [All stops and charges](completion.csv) · [Supplementary runs](economy_completion.csv)

## Reproduce

From the repository root run `bash transition_tdvp/accumulation_control/reproduce.sh verify`. Use `smoke` for a fresh five-policy split, `tests` for the regression suites, `baseline` for the reviewed study or `fresh` for a full rerun. See [methods and file guide](METHODS.md) for dependencies, data provenance and limits. All changes live in this directory.
