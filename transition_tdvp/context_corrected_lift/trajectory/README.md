# Connected spin, bath and interior probe

The revised combined lift passed **92 of 184 branches**, preserving all 22 V2 passes. Ranked S-II-P passed all 184. The comparison starts each arm at the product state and checks every accepted physical prefix. The 184 branches share eight spin histories, so the counts describe this inventory. They are not independent trials.

[Replay and scoring](REPLAY.md) · [First freeze](FIRST.md) · [Revised decision](revision/decision.json) · [Coverage](revision/coverage.csv) · [Every score](revision/scores.csv.gz) · [New raw jobs](revision/data/) · [Unchanged jobs and first freeze](data/)

| Method | Passed | First miss in spin | Bath | Probe | Worst guarded peak | Numerical seconds |
|---|---:|---:|---:|---:|---:|---:|
| V2 | 22 | 114 | 23 | 25 | 77.066% | 12.62 |
| V2 fit + revised correction | 25 | 114 | 23 | 22 | 71.862% | 27.62 |
| New fit alone | 91 | 84 | 8 | 1 | 35.135% | 30.16 |
| New fit + revised correction | 92 | 79 | 8 | 5 | 35.305% | 43.38 |
| Ranked | 184 | 0 | 0 | 0 | .246% | 68.90 |

![First stage lost on each branch and shared ranked preparations](revision/branches.png)

All nonpasses were confirmed accuracy losses. No process or time stops occurred. [Costs](revision/totals.csv) charge each shared spin prefix once, including setup, plus all separate layers and probes. Jobs ran under variable system load. These timings describe the individual runs. The combined arm reached bond 32, working rank 64, depth 679 and process high-water mark 106.9 MiB including observers. Ranked reached 40, 128 and 91.3 MiB respectively for bonds, working rank and memory. Its probes used the midpoint backend 116 times and the site backend 68 times.

## How much the fit and correction contributed

At $V>0$, combined passed 51 of 124, up from 14 for V2. At $t\ge .2$, counting both coupled and uncoupled branches, it passed 32 of 120, up from one. Combined retained all 91 fit-only passes and added $N=5,V=.5,t=.5,p=0$, reducing its guarded peak from 1.1630% to .8779%. Five other first misses moved from spin to the probe. Relative to fit alone, the revised correction reduced peak error by more than $10^{-6}$ on 104 branches and increased it by that much on 21. The worst combined peak, 35.305%, occurred during bath reconstruction at $N=7,V=4,t=2,p=.5$. This is slightly worse than the largest fit-only error.

[Correction records](revision/corrections.csv) show 1,236 eligible overlaps and 1,022 applied corrections on the combined arm. The other 214 requests were tiny. Memory reached three prior links, with at most 4 KiB for the stored discrepancy matrix. The query union was at most six sites at a single time. The cumulative span through history reached seven. Processing feedback took 17.18 s within the total above. The largest checked composite or primary gate defect across the mixtures was below $5.6\times10^{-13}$.

## Small losses across the entire history

| Fixed four-site criterion | Branches | V2 passed | Fit alone passed | Combined passed |
|---|---:|---:|---:|---:|
| Final probe loss at most .0001 nats | 84 | 15 | 76 | 76 |
| Every split mixture including probe at most .0001 nats | 70 | 15 | 67 | 67 |

At V2's actual selected widths only 44 branches were low throughout and 15 passed. Combined always takes width four. Ranked uses continuous spin evolution so it has no corresponding split factors. The three combined misses with uniformly low loss occurred on the short one-step controls. At $N=5,V=32,p=0,.5$ and $N=7,V=64,p=0$ the split discrepancies themselves were 1.481% and 1.784% respectively. The largest guarded error along the exact split spin history on these branches was below .00241%.

Across all [1,270 dissipative spin factors](revision/factors.csv) the combined numerical gate erred by at most .844% on its exact input. Nevertheless 79 branches first missed in spin. At seven sites and $V=4$ the guarded spin peak reached 26.697% by $t=2$. The largest spin loss there was .00608 nats, above the low-loss threshold. These data alone do not isolate compression from accumulated error. The [independent spin experiment](../PLAN.md) separates those effects.

For the 365 bath mixtures, all 25 with loss at least .1 nats also had measured four-site optima above 1%. Every lift missed those endpoints. The largest ranked error there was .1250%. At $N=7,V=.5,t=1,p=.5$, the central bath operation had loss .29805 nats, optimum 24.802%, actual combined gate error 25.186% on the true input and post-cut connected error 30.412%.

Of 189 low-loss bath mixtures, 27 combined gates missed 1% on their true input. All 27 had already received a numerical preparation outside 1%. For example at $N=7,V=0,t=2,p=.5$, the last bath update had loss and optimum at roundoff. The incoming error was 29.521%. The fitted gate missed by 22.897% on the true root and produced 9.662% signed error on the numerical path. A gate chosen from a poor preparation can remain unreliable even at zero loss.

The combined [pre-correction training residual](revision/diagnostics.csv) had pooled AUC .973 for predicting individual true-input misses. A .002 warning threshold missed six of 219 bad gates and flagged 382 successful ones. The physical marginal check gave AUC .958 with 67 missed gates and five false alarms. Both signals have limitations. Neither certifies a complete history.

## Shared imperfect checkpoints

[Transfers](revision/transfer.csv) hold the submitted tensor digest fixed. On ranked preparations, V2 hit 36 intended probe endpoints and combined reached 128. The strong transient at $N=7,V=64,t=1/64$ illustrates the change. Numbers are raw signed endpoint percentages. The optimum uses the exact preparation. The solver columns all use the same approximate ranked preparation.

| Bath probability | Four-site optimum | V2 | Combined | Ranked |
|---:|---:|---:|---:|---:|
| 0 | .04947 | .12733 | .06947 | .04624 |
| .5 | .14557 | 19.47990 | .14748 | .02394 |

On its own inputs combined reached 92 intended endpoints and 121 endpoints against the channel applied to the submitted $YY^\dagger$. Discarding its history just before the probe gave 92 and 122. Ranked consuming combined inputs reached 98 intended endpoints and 176 incremental ones, including 51 off-domain cases with adjoint defect above $10^{-7}$. There were 14 such violations in the V2-to-ranked transfer. Swaps and restarts have no connected credit.
