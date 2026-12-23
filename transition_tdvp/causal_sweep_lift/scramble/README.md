# Test B · Adaptive context under scrambling

**The new controller recovers all 34 failed nine-site change-mode probes at $V=3$.** It widens the fitting context from six to eight sites while acting on six. On the 240 primary exposures both lifts pass the same 150. The strong seven-site and high-loss bridge failures remain. Every exposure is cold, so this study measures context and cost. It cannot establish a reduction in accumulated drift.

[Design](PLAN.md) · [Policy](../cold.py) · [Audit](audit.py) · [Clustered outcomes](clusters.csv) · [All exposure diagnostics](diagnostics.csv.gz)

![Median residual and signed pre-cut action errors by scrambling depth](context.png)

## Fresh first attempts

The previous lift is the published joint predictor with signed feedback. The candidate is its [frozen context revision](../cold.sha256). Ranked S-II-P was rerun on the primary inventory, with 120 general midpoint solves and 120 orbit shortcuts. [Archived controls](summary.json) include the prior Adaptive, joint and ranked measurements separately. No new seeds were held back in this replication. Each seed defines a nested depth sequence. The zero-depth starting point repeats within a family.

| Exposure set | Inputs | Previous | New | Ranked |
|---|---:|---:|---:|---:|
| Seven sites, strong | 30 | 0 | 0 | 30 |
| Seven sites, early or uncoupled | 60 | 60 | 60 | 60 |
| Eleven sites, exterior | 30 | 30 | 30 | 30 |
| Low bridge, both modes | 60 | 60 | 60 | 60 |
| High bridge, both modes | 60 | 0 | 0 | 60 |
| **Primary** | **240** | **150** | **150** | **240** |
| Spectator SWAP | 4 | 2 | 2 | — |
| Nine sites, $V=3$, change | 54 | 20 | 54 | — |
| Nine sites, $V=3$, nominal preserve | 54 | 54 | 54 | — |
| Nine sites, $V=3.25$, both modes | 72 | 72 | 72 | — |
| Additional early and exterior controls | 72 | 72 | 72 | — |
| Additional low bridges | 36 | 24 | 36 | — |
| Farther-out controls | 84 | 84 | 84 | — |
| **Additional exposures** | **376** | **328** | **374** | — |

The 34 recovered $V=3$ change-mode probes comprised 32 accuracy misses and two previously inconclusive results. Each of the nine seeds now passes all six depths. Previous seeded counts in inventory order were 2, 3, 3, 1, 2, 3, 2, 1 and 3. The last three seeds (709381–709383) had passed 6/18 in the earlier report. They now pass 18/18. The other twelve gains came from previously over-budget low bridges. Those gains are sensitive to machine load. There were no paired losses.

## How the window decisions changed

At 6/6, the controller evaluates $\sqrt{2|1-\|T\|_F|}$ for its predicted amplitude $T$. Above .003 this can trigger a wider query even when its own residual and physical marginal checks are small. On $V=3$ change-mode probes the statistic ranged from .00337 to .00658. The previous controller selected 6/8 for two of 54 probes. The new one selected 6/8 for all 54. The median residual against its own target increased from .299% to .471% while the median exact-input pre-cut error decreased from 1.034% to .484%. At $V=3.25$ the statistic stayed below .000410, neither method widened and all 72 passed.

There is a cost to that larger context. In the nominal $V=3$ preservation sequences **all 45 nonzero-depth candidate queries reached the scramble**. They remain in coverage with no preservation claim. The four-site reference partition still has its original geometry. Every farther-out control remained disjoint. We check the union of actual reads including rejected proposals. A memory screen before allocation is recorded separately. Across all 108 sequences the maximum drift in fixed-window CMI, loss or optimum was below $2.06\times10^{-8}$, in displacement below $8.86\times10^{-14}$ and in the checked physical spectra below $1.34\times10^{-14}$. For queries disjoint from the scramble the maximum local marginal drift was below $2.28\times10^{-14}$. Spatial Schmidt spectra can change.

The revised controller can also skip the 4/6 fit when the initial four-site fit has at least 128 exterior columns and the six-site workspace fits. With more than 64 exterior columns on six sites it vetoes a further halo fit. On the primary inventory its selected contexts consisted of 85 at 4/4 and 155 at 6/6. The previous counts were 85 at 4/4, 80 at 6/6 and 75 at 6/8. The most demanding high bridge still has no feasible six-site action at the target accuracy. All 30 strong seven-site calls missed, including 19 with feasible support.

## Resource and integrity checks

| Primary inventory | Previous | New | Ranked |
|---|---:|---:|---:|
| Solver seconds | 409.98 | 391.48 | 58.68 |
| Rejected proposal seconds included above | 54.01 | 28.40 | — |
| Independent observation seconds | 97.21 | 119.84 | 37.09 |
| Four-second budget stops | 52 | 56 | 0 |
| Within-budget support failures | 19 | 15 | 0 |
| Within-budget fitting failures | 19 | 19 | 0 |
| Memory or numerical failures | 0 | 0 | 0 |

All primary budget stops occurred on high bridges. The previous joint archive reported 146 passes under different load. Four low bridges that previously timed out completed within budget on this fresh replay. The measured time ratio .955 comes from concurrent first attempts. It does not establish a speedup. Timings include setup, fitting, rejected work and compression. Preparation and independent observation are timed separately. Shared baseline observation is charged to the first arm in each worker. Peak process RSS was 713.11 MiB against the 2048 MiB watchdog. The largest primary candidate input, retained exterior, split rank and temporary rank were 64, 64, 64 and 100. Including all extensions they were 256, 64, 80 and 256. Requiring both input and output bonds at most 128 would retain only 296 of the candidate's 524 total passes. The peak unitary defect was below $1.63\times10^{-13}$.

Every accepted checkpoint uses signed Frobenius distance to the positive reference root plus conversion error, $2\times10^{-8}$ and $2\times10^{-6}$, with an additional $2\times10^{-6}$ for joins. Completion within four solver seconds and strict guarded error below .01 are required. All fresh paired solvers received exactly matching input bytes. On 208 reconstructions the candidate worker loaded the saved baseline train after checking its distance from the new export, at most $2.23\times10^{-14}$. The target train digests differed on 168 fresh pairs. Compared with the old archive, 180 input and 228 target digests differed. All such differences occurred on the nine-site or derived padded frames with independent dense conversion checks. The maximum measured conversion error including spectator leakage was below $4.60\times10^{-13}$. The previous lift's pre-cut errors agreed with the old archive to $1.58\times10^{-13}$ across the inventory. All primary input hashes reproduced exactly.

## Reproduce

From the repository root, use the [parent environment](../README.md) with Python assertions enabled.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
out=$(mktemp -d)
export MPLCONFIGDIR="$out/mpl" XDG_CACHE_HOME="$out/cache"
d=transition_tdvp.causal_sweep_lift.scramble
shasum -a 256 -c transition_tdvp/causal_sweep_lift/cold.sha256
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider transition_tdvp/causal_sweep_lift/scramble
```

For fresh runs use a disposable checkout. Packing replaces the measurements. Keep the scratch folder until the candidate has consumed every matched input. The two stages can run consecutively. In the measured run the candidate started while the last baseline jobs were still running. The campaign is split over three single-threaded workers per stage. All physical data are generated before entering the corresponding solver. The base launcher uses the previous joint lift and, on the primary inventory, the default ranked exposure. Use the candidate launcher for the new arm to bind the cold policy hashes. Each job is a full seeded sequence with its own process and watchdog.

```sh
for i in 0 1 2
do
    python3 -Bu -m "$d.campaign" "$out" base --parts 3 --shard "$i" >"$out/base$i.log" 2>&1 &
done
wait
python3 -m "$d.campaign" "$out" base --pack
python3 -m "$d.audit" --base
for i in 0 1 2
do
    python3 -Bu -m "$d.candidate" "$out" --parts 3 --shard "$i" >"$out/sweep$i.log" 2>&1 &
done
wait
python3 -m "$d.candidate" "$out" --pack
python3 -m "$d.audit" --write
python3 -m "$d.audit"
python3 -m "$d.figure"
```

[Baseline traces](base.jsonl.gz) and [candidate traces](sweep.jsonl.gz) retain first attempts, exact tensor digests, attempted proposals, source hashes, costs, rejections, selected ranks and signed checkpoint errors. [Diagnostics](diagnostics.csv.gz) add the cost veto, root mass diagnostic and actual contact flags. [Clusters](clusters.csv) group nested depths. [Summary](summary.json) separates fresh comparisons from archived controls, and [the audit](audit.py) verifies all three inventories against the previous physical sequence and fixed geometry.
