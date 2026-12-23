# Two baths on a periodic spin chain

How far must a unitary reach to update a canonical purification? We compare a marginally fitted lift and spatial S-II-P under **every physical channel** of twenty layers. At 8 and 10 spins the five-site lift passed every unbiased case and missed the first biased channel in every case. The projected method passed every core case. The cost comparison is conditional on both methods passing the same 1% test.

[Scientific report](REPORT.md) · [Vector figures](figures/comparison.pdf) · [Algorithms](METHODS.md) · [Reproduction guide](REPRODUCE.md)

![Error accumulation, placement and replay on the coherent two-site bath](figures/drift_B.png)

Run the archived checks from the repository root with the [listed dependencies](REPRODUCE.md).

```sh
transition_tdvp/complete_layers/reproduce.sh check
```

## Reading the archive

`B10-10-W-1` means the coherent pair bath at ten spins, $J=0.5,\eta=0$, left-heavy five-site lift, first trial. A denotes single-site flips. The two input flags select $J=0,0.5$ and $\eta=0,0.9$, in that order. L is the narrow lift, W the five-site lift, R the five-site alternative in B, and S the spatial projected solver.

| Question | Evidence |
|---|---|
| What was fixed before timing? | [Plan, source digests and budgets](data/plan.json) |
| Which runs passed each depth? | [All prefixes](data/summary.csv) and [nonpassing trajectories](data/failures.csv) |
| Which timings can be compared? | [Paired successes](data/pairs.csv), [timing distributions](data/timings.csv) and [initial timing series](data/concurrent.csv) |
| What happened at each channel? | [Compressed CSV](data/events.csv.gz), [per-layer losses](data/layers.csv), [reference statistics](data/refstats.csv) |
| Did a good local unitary exist? | [Support scans and pilot](OPTIMA.md), [all 8/10 windows](data/optima.csv), [12-site omissions](data/omitted.csv), [larger rings](data/large_windows.csv) |
| What was independently checked? | [Density observer](REFERENCE.md), [large-ring observer](LARGE.md), [projected adapter](PROJECTED.md), [software and release checks](verify.py) |

## Figure index

- [First and later flips](figures/support_A.png) and [pairs](figures/support_B.png) compare physical buffer length with the best attainable error.
- See the full trajectories for A at [8](figures/path_A8.png), [10](figures/path_A10.png) and [12](figures/path_A12.png) and B at [8](figures/path_B8.png), [10](figures/path_B10.png) and [12](figures/path_B12.png) sites.
- Costs versus size for A cover depths [1](figures/cost_A_D01.png), [6](figures/cost_A_D06.png), [10](figures/cost_A_D10.png), [20](figures/cost_A_D20.png). For B see [1](figures/cost_B_D01.png), [6](figures/cost_B_D06.png), [10](figures/cost_B_D10.png), [20](figures/cost_B_D20.png).
