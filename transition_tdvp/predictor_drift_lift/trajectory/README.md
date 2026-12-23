# Connected Test A

**The joint lift passes 130 of 184 branches, recovering 11 without losing an Adaptive pass.** The new predictor recovers exactly these same branches with the old feedback. The new feedback reduces some large errors but adds no passes here. Ranked S-II-P passes all 184. These previously published paths are replications. They share spin prefixes, so the branch counts do not represent independent samples.

## Full trajectories

Each method prepares its own spins from the product state at five and seven sites. The eight preparations cover $V=0,0.5,4$ at both sizes and short strong-field controls at 32 and 64 respectively. Fork each bath independently at the prescribed time, then continue through the central XX probe. Measure the distance to the signed principal-root target at every accepted prefix with the same $2\times10^{-6}$ margin. Lift grades include individual factors against the split reference and completed steps against continuous dynamics. Ranked grades include accepted continuous spin and channel updates. The common checkpoint comparison uses only matched physical times, bath map endpoints and completed probes.

| Arm | Passed / 184 | Common / 184 | First spin loss | Bath | Probe | Charged s | Observer s | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive | 119 | 119 | 59 | 0 | 6 | 29.39 | 45.14 | 74.88 |
| Predictor only | 130 | 130 | 49 | 4 | 1 | 62.83 | 87.86 | 151.01 |
| Drift only | 119 | 119 | 59 | 0 | 6 | 52.24 | 74.12 | 126.68 |
| Joint | 130 | 130 | 49 | 4 | 1 | 45.03 | 60.78 | 106.40 |
| Ranked S-II-P | 184 | 184 | 0 | 0 | 0 | 77.81 | 16.38 | 94.51 |

All gains occur on interacting paths. At $V=4,t=0.2$ both sizes recover all five bath settings. At seven sites and $V=0.5,t=0.5$ the zero-bath branch also recovers. All four first bath losses and the single first probe loss for the joint method occur at seven sites, $V=0.5,t=1$, where Adaptive had already failed during the spin.

![Spin errors against the continuous reference and coverage against per-path charged time](spin.png)

For $N=7,V=4$ the joint method passes 15/30 branches. Predictor only, no feedback and instantaneous feedback also pass 15, while Adaptive and drift only each pass 10. At $T=2$ the spin endpoint errors are 6.330% for Adaptive, 6.200% for predictor only, 5.459% for drift only, **4.763% for joint**, 6.499% without feedback and 6.228% with instantaneous correction. Even exact application of the split evolution differs from the continuous target by 1.067%. At $N=7,V=0.5,T=2$ the joint endpoint remains at 1.490%. Neither long interacting trajectory reaches 1%.

Over all paths, the joint peak decreases on 90 branches and increases on 37 relative to predictor only, counting changes larger than $10^{-8}$. The largest increase is 0.486 percentage points. The worst guarded error drops from 11.945% to 10.325%. The median joint peak (0.317%) exceeds the Adaptive median (0.273%). These adaptive comparisons include changes to support and truncation. See [paired peaks](paired.csv) and [spin steps](spin.csv).

## CMI loss and where errors enter

* All four lift arms pass 80/84 when the final probe has fixed four-site loss at most $10^{-4}$ nats. They pass 67/70 when **every** mixture does. The three misses in the latter cohort already have splitting errors of 1.481% or 1.784% in the strong-field controls. Their lift errors against the split prefixes stay below 0.0025%.
* The largest fixed four-site probe loss is 0.0728 nats. No final probe reaches the 0.1 high-loss bin. For 25 paths at least one earlier factor reaches that bin. All four lifts pass 12 of those 25. On the actual selected supports, all four pass 76 of 80 low-throughout paths and none has a high-loss path. Ranked passes every branch in the shared fixed-partition cohorts, using the lift labels for stratification.
* Across 1,270 distinct joint spin mixture applications the largest exact-input, pre-cut action error is 0.281%. Small individual errors can still accumulate. The largest corresponding bath and probe errors are 8.177% and 2.417%. The largest truncation displacement over all stages is 0.0249%. See [factors](factors.csv) and [cohorts](coverage.csv).

## Imperfect inputs

The [probe transfers](transfer.csv) use each producer's exact serialized numerical output. Each cell below gives guarded passes out of 184 for the intended probe target and for the target obtained by applying the probe to the numerical incoming density. Assess just the probe here. Both lifts begin cold on these inputs.

| Producer | Adaptive | Joint | Ranked |
|---|---:|---:|---:|
| Adaptive | 119 / 154 | 128 / 157 | 129 / 184 |
| Joint | 124 / 154 | 130 / 158 | 131 / 184 |
| Ranked | 158 / 158 | 163 / 162 | 184 / 184 |

Ranked receives 71 off-domain Adaptive inputs and 104 off-domain joint inputs. Its transfer results there are diagnostic. Only 129 Adaptive and 131 joint inputs already meet the intended tolerance. Warm own-producer probe counts equal the corresponding cold counts. These aggregate ties do not establish equality of the tensors.

A [secondary diagnostic](warm.csv) after freeze matches eight spin inputs from Adaptive and ranked at $N=7,V=4$, $t=0.2,0.5,1,2$. Reconstruct a $p=0.3$ bath from empty history, then continue with a warm probe. All six lift arms pass the complete input, bath and probe check only for the ranked input at $t=0.2$. Each passes four incremental probe checks. Median final intended error is 2.017% joint, 2.189% predictor only and 2.225% Adaptive. This supplementary run has no role in the release decision.

## Resources and reproducibility

The [decision](decision.json) meets the connected coverage and cost limits. Charged time is 1.532 times Adaptive, counting each preparation once. Panel B instead charges the entire standalone path for each branch. First attempts under varying machine load support no speed claim. The full campaign has zero timeouts, memory stops or inconclusive grades. Peak process RSS is 97.86 MiB across the 106 jobs. Peak joint gate workspace is estimated at 9,056,256 bytes. The joint memory matrix requires at most 4,096 bytes and 806 mixtures use a nonzero prior. There are 992 accepted corrections, maximum age three, maximum reach seven and maximum gate defect $2.07\times10^{-13}$. Joint stored and temporary ranks peak at 64. Ranked peaks at 40 stored and 128 working. Restricting passing paths to observed stored bond at most 32 retains 120 joint, 115 Adaptive and 144 ranked.

All 920 repeated baseline grades agree with the published archive, including the cold and shared-input checks. **43 Adaptive exports have different tensor digests** at seven sites ($V=0.5,4$). This affects 129 archived comparisons. The largest absolute difference in a guarded full-path peak is $2.42\times10^{-10}$ and in final incremental probe error is $2.30\times10^{-5}$. The origin of the byte differences remains unresolved. Every fresh shared input matches its own producer digest, with conversion norm below $1.3\times10^{-15}$. No changed input replaced an archived record.

See the [plan](PLAN.md), [replay instructions](REPLAY.md), [raw jobs](data/), [branch scores](scores.csv.gz), [timings](totals.csv), [warm records](warm.jsonl.gz) and [audit](audit.py).
