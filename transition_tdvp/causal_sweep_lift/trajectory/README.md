# Connected Test A

**The refined sweep passes every spin checkpoint through $T=2$ on all four interacting histories.** Its worst guarded peak is 0.272%. The previous joint lift passes none of those four histories on the same mesh. With the independent bath and probe stages included the sweep passes 145 of 184 branches. All 39 remaining first failures are after spin preparation. These are calibration and replication runs. The [parent study](../README.md) reports the separate transfer tests.

![Connected coverage, spin errors and the signed contributions to drift](connected.png)

## Paired replay

Every method starts from its own product state. Each preparation is charged once. Every independent fork inherits the corresponding solver state and history. Each branch must stay strictly below 1% in global signed-root distance with $2\times10^{-6}$ added to the peak. This includes every lift factor against the split target, every completed spin step against continuous evolution, all ranked steps and subexposures, bath reconstructions and the probe. Restricting the comparison to shared spin clocks, completed bath maps and layers, and final probes gives the same five counts. All 920 branch records completed within budget.

| Method and ceiling | Long spins / 4 | All spins / 8 | Full branches / 184 | First loss, spin / bath / probe | Solver s | Observer s |
|---|---:|---:|---:|---:|---:|---:|
| Joint .05 | 0 | 2 | 130 | 49 / 4 / 1 | 42.37 | 56.48 |
| Sweep .05 | 3 | 5 | 139 | 9 / 25 / 11 | 31.84 | 34.47 |
| Joint refined | 0 | 3 | 119 | 65 / 0 / 0 | 64.89 | 93.45 |
| Sweep refined | 4 | 8 | 145 | 0 / 26 / 13 | 59.71 | 64.49 |
| Ranked S-II-P, continuous | 4 | 8 | 184 | 0 / 0 / 0 | 101.45 | 17.10 |

Against the fresh joint run at the same ceiling, the sweep gains 9 branches at .05 and 26 on refinement, with zero paired losses in either comparison. The corresponding solver cost ratios are 0.751 and 0.920. Worker load varied, so these timing measurements do not establish a speedup. The single ranked run is reused across meshes. Spin prefixes are shared across branches. Counts describe this inventory and cannot be treated as independent draws.

The [plan](PLAN.md) retains the original clocks and the 180 / 30 / 12 second spin, bath and probe budgets. The refined external step ceiling is $\min(0.025,0.25/\omega_{\max})$, where $\omega_{\max}$ is the largest absolute coherent angle per unit time in the physical split. This gives .025 for the six standard preparations and .015625 and .0078125 for the two short controls. Reference roots, CMI losses and feasibility bounds are strictly observer quantities.

## Long interacting spins

The peak columns include the guard. The split column gives the sweep's largest retained error relative to the split root over all factor endpoints. The final column in percent uses the continuous root at $T=2$ without the guard.

| $N$ | $V$ | Joint peak % | Sweep peak % | Sweep split peak % | Sweep final % | Sweep spin s |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .5 | 2.67959 | .07348 | .07348 | .04159 | 1.08 |
| 5 | 4 | 9.11774 | .21858 | .21858 | .20696 | 1.12 |
| 7 | .5 | 1.56249 | .06252 | .04156 | .05561 | 22.01 |
| 7 | 4 | 4.91395 | .27194 | .13402 | .26358 | 21.76 |

Two diagnostics separate the mesh effect from accumulated lift error.

* On $N=7,V=4$ with ceiling .05, the sweep misses at 1.09600% peak. The split reference itself reaches 1.09606% relative to the continuous root. The sweep stays within .25738% of the split root at every factor. Refinement reduces the splitting peak to .27174%.
* Refining the joint method alone loses 15 branches and recovers four. The $N=7,V=0$ joint run reaches a 1.2648% peak despite a .2096% endpoint. Grading endpoints alone would conceal that failure.

## Where the error goes

Let $X,Z$ be consecutive exact split roots, $Y,Y'$ the corresponding retained roots, and $U$ the realized paired unitary including any steering. Define $a^2=\|UX-Z\|^2$, $b^2=\|UY-Z\|^2$ and $e^2=\|Y-X\|^2$. The change in squared signed distance is

$$
\|Y'-Z\|^2-e^2
= a^2 + \underbrace{(b^2-a^2-e^2)}_{\text{cross}}
+ \underbrace{(\|Y'-Z\|^2-b^2)}_{\text{cut}}.
$$

The [gate checks](checks.py) sum this identity on realized compressed inputs. It measures interference on the actual trajectory. A separate uncut replay would have different inputs. For $N=7,V=4$ on the refined mesh the joint lift sums to $1.73035\times10^{-4}$ in local squared action, $+2.24539\times10^{-3}$ in cross terms and $-3.9581\times10^{-6}$ from cuts. The sweep's local squared action **increases** to $2.31984\times10^{-4}$. Its cross term of $-2.31945\times10^{-4}$ cancels almost all of this, with negligible net cut contribution. Mixtures contribute $-4.35823\times10^{-5}$ and coherent factors including steering contribute $-1.88362\times10^{-4}$ to that cross term.

## Remaining branch failures

The [offline observer](feasibility.py) computes the best true-input paired-unitary distance $d_*$ at each bath mixture and probe. Every proper contiguous support containing the operation fits in a maximal interval of length $N-1$. We check every eligible such interval by a polar fit and independently by a thin-QR trace norm. For any realized unitary on an allowed interval, with displacement $\delta=\|Y'-UY\|$ from its subsequent cut,

$$
d_* \leq \|UX-Z\|
\leq \|Y-X\|+\delta+\|Y'-Z\|.
$$

Consequently if $d_*>2(0.01-2\times10^{-6})+\delta$ the adjacent checkpoints cannot both pass with that displacement. The [audit](audit.py) allows an additional $10^{-7}$ for roundoff. A one-step optimum over 1% alone does **not** imply a failed branch, since a nonzero incoming error can help.

| Maximal window rule | Branches with a one-step optimum at or above the guarded limit | Branches excluded by the adjacent bound |
|---|---:|---:|
| Centered | 37 | 10 |
| Best permissible placement | 32 | 9 |

All nine placement-independent exclusions occur on the last three-site bath map at $N=5$. The largest optimum is 4.503% at $V=4,t=2,p=.5$, forcing at least about 2.25% error on one side for a negligible cut. These bounds apply to one proper-interval unitary per factor with the measured cut displacement. They leave other factorizations open. The offline computation took an additional 6.45 seconds.

The 39 refined sweep losses include all 37 branches above the centered one-step limit. The other two first cross in the bath at $p=1-e^{-t}$. At $N=5,V=.5,t=2$ the last bath optimum is .9160%, the retained error reaches 1.0464% and the probe recovers to .9875%. At $N=7,V=4,t=1$ the last bath optimum is .5043%, the incoming error is .9955% and the retained error reaches 1.4922%.

At fixed width four and CMI loss at most $10^{-4}$ on the probe, the refined sweep passes 84/84 versus joint 81/84. Requiring that bound at every mixture gives 70/70 for each. At the solver's chosen widths the two cohorts differ, with sweep 114/114 and joint 80/80. These associations leave the cause of individual improvements open.

## Resources and reproducibility

The refined sweep charges 9,015 physical factors including 1,676 steering attempts with 1,176 compositions. It accepts 2,576 prior insertions across mixtures and coherent gates and uses cached moments at 2,755 factors. Peak filter and moment ages are 8 and 13 gates, with maximum payloads of 256 and 2,048 bytes respectively. The largest fresh query spans six sites and the history can reach seven. Peak stored and work bonds are 64 at cap 128, estimated scratch is 14,102,528 bytes and process RSS peaks at 125.42 MiB. Maximum defect is $6.57\times10^{-14}$ or less and the largest cut displacement is below $9.84\times10^{-10}$.

All published baseline grades reproduce. Ranked exports match byte for byte. Sixty joint branch export hashes differ from the archive, with maximum peak difference $2.56\times10^{-12}$. The source of those byte differences remains unresolved. Each fresh probe receives its own recorded bath export with matching digest.

See [replay commands and field definitions](REPLAY.md), [ordered jobs](data/), [branch scores](scores.csv.gz), [job totals](totals.csv), [observer records](feasibility.json.gz) and [paired decisions](decision.json).
