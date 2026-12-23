# Suppressing coherent accumulation in a local unitary lift

[Method](METHOD.md) · [Reproduction](README.md) · [Plan](PLAN.md) · [Combined decision](decision.json) · [Test A isolated](isolated/README.md) · [Test A connected](trajectory/README.md) · [Test B](scramble/README.md)

**All four long interacting spin preparations and all six new seven-site histories stayed below 1% at every required checkpoint on the refined mesh.** The largest guarded peak was **0.2924%**. The previous predictor with signed feedback passed zero of these ten on the same mesh. The full connected test, including independent baths and probes, still has 39 failures. The new rule uses local map data, tensor dimensions and prior local outputs. The seven-site example often retains complete information in those coordinates, so this experiment does not establish large-chain efficiency.

![Peak errors, signed cross terms, fixed-gate replay and removal of individual corrections](drift.png)

## What was compared

[The previous release](../predictor_drift_lift/README.md) is the primary comparator. All earlier parameter sets were available during development. The cold policy was fixed and rerun on all 902 isolated A and 616 B inputs before the warm policy was fixed. The final class calls the same frozen selector on a first channel. Unit tests compare the two entry points. The second freeze covered the warm implementation, the controls and six previously untested histories. No model labels, coupling constants, CMI values, observer errors, future gates or reference roots are used to select an action. Calibration on known examples and testing new parameters in the same family leave transfer to other long-time models open.

The spin grade is the maximum signed Frobenius error against the positive root at **every** split factor and against the continuous reference after **every** full step, plus $2\times10^{-6}$. Passing requires completion and a strict value below .01. The external controller caps the refined step by $\min(.025,.25/\omega_{\max})$, using the largest coherent angle rate in the supplied split. The four long cases and all six new histories use .025. The primary panels preserve their original schedules, guards, time limits and count all first attempts.

| Inventory | Previous | Sweep | Ranked S-II-P | Sweep / previous solver time |
|---|---:|---:|---:|---:|
| A isolated, main | 403/576 | **411/576** | 482/576 | 1.598 |
| A low-loss main subset | 68/68 | 68/68 | 68/68 | |
| A connected, original ceiling .05 | 130/184 | **139/184** | 184/184 | .751 |
| A connected, refined | 119/184 | **145/184** | 184/184 | .920 |
| B primary | 150/240 | 150/240 | 240/240 | .955 |
| B additional probes | 328/376 | **374/376** | — | |

No matched passes were lost on the four primary comparisons. Ranked S-II-P was rerun as an independent comparator. Its continuous connected run is shared across both ceilings. Ranked main had 90 time stops and four accuracy misses, against 515 passes in its earlier archive. Solver times include rejected fits and exclude independent observation. Concurrent load affected budget outcomes. These ratios test the release limits and do not establish a speedup.

## Long interacting spins

The first four histories are independent preparations in [connected A](trajectory/README.md). The remaining six use the same fixed sweep on the new seven-site histories. All peaks include the guard. The final column is the retained continuous endpoint error before the guard.

| $N$ | $V$ | $T$ | Previous peak % | Sweep peak % | Sweep final % |
|---:|---:|---:|---:|---:|---:|
| 5 | .5 | 2 | 2.6796 | .0735 | .0416 |
| 5 | 4 | 2 | 9.1177 | .2186 | .2070 |
| 7 | .5 | 2 | 1.5625 | .0625 | .0556 |
| 7 | 4 | 2 | 4.9139 | .2719 | .2636 |
| 7 | 1.25 | 2 | 4.7994 | .1439 | .1042 |
| 7 | 2.35 | 2 | 7.1339 | .2189 | .1747 |
| 7 | 3.55 | 2 | 5.4780 | .2461 | .2363 |
| 7 | 4.4 | 2 | 4.4855 | .2924 | .2914 |
| 7 | 2.15 | 3 | 7.9099 | .2246 | .1772 |
| 7 | 3.35 | 3 | 7.0805 | .2336 | .1993 |

The original .05 ceiling passes three of the four long cases. At $N=7,V=4,T=2$ the sweep peaks at 1.0960% and the exact split reference itself reaches 1.0961% relative to continuous evolution. Halving the ceiling gives .2719%, and halving again gives .0708%. At the three resolutions the corresponding terminal uncut errors relative to the split target are .0197%, .0199% and .0200%. The continuous error at .05 is dominated by discretization. Refinement alone leaves the previous method far above tolerance. The full [mesh table](mesh.csv) includes all 48 runs and 77,312 factors. The sweep passes 17 of 18 prior settings, missing only the coarse case above.

## How cancellation was measured

Replay the actual fitted gates without compression, including any steering. [The exact identity](METHOD.md#detecting-coherent-accumulation) is $\|e_{\rm end}\|^2=R^2+C$, where $R$ is the root-sum-square of the local exact-input errors and $C$ is their accumulated signed interference with transported error. The individual terms can be larger even as the total becomes small. The error measurements in this table use the exact split target.

| $V,T$ | Previous uncut % | Sweep uncut % | Previous $10^3 C$ | Sweep $10^3 C$ |
|---|---:|---:|---:|---:|
| 1.25, 2 | 4.9020 | .0334 | +2.2457 | −.2125 |
| 2.35, 2 | 7.1784 | .0746 | +4.8656 | −.4247 |
| 3.55, 2 | 5.5266 | .0259 | +2.8470 | −.2820 |
| 4.4, 2 | 4.5388 | .0162 | +1.9090 | −.1968 |
| 2.15, 3 | 7.9022 | .1341 | +5.8301 | −.5943 |
| 3.35, 3 | 7.1407 | .0662 | +4.7729 | −.4509 |

On these six histories the median guarded peak drops from 6.2793% to .2291%, and median uncut error drops from 6.3336% to .0498%. Median $R$ rises from 1.568% to 1.871%. The median absolute cross term drops from .003810 to .0003533 and its sign reverses on every path. Median solver time rises from 16.17 to 23.80 seconds. The earlier cut tiers also pass all six with a median peak of .2293%.

At $N=7,V=4$, ceiling .025, the [previous fixed-gate replay](../predictor_drift_lift/mesh.csv) gives $R=1.3154\%$, $C=+.002290$ and 4.9629% terminal error. The sweep gives $R=1.5231\%$, $C=-.000231945$ and .0199% terminal error. The direct final displacement from compressing the same sequence is $3.91\times10^{-9}$. Coherent factors contribute $-.00018836$ of the cross term. The [connected observer](trajectory/README.md#where-the-error-goes) also computes the telescoping identity on the live compressed states, which accounts for cuts differently.

## Which changes were necessary here?

All rows use $V=4,T=2$ and the .025 ceiling. Entries are guarded peaks in percent. Each control changes one aspect of the new sweep. Disabling the carried residual also removes the opportunity to steer.

| Variant | $N=5$ | $N=7$ |
|---|---:|---:|
| No carried insertion | 12.5023 | 6.8889 |
| No steering on coherent gates | 9.3913 | 5.0462 |
| Previous age limit of three | 9.3913 | 3.1349 |
| No moment refinement | 2.0411 | 1.1071 |
| Previous cut tiers | .2185 | .2718 |
| Full sweep | **.2186** | **.2719** |

A separate [post-freeze sensitivity check](sketch.py) restricts the local residual and update to the leading half or three quarters of the marginal eigenspace. The seven-site peaks are .7084% and .5179%, but the five-site peaks are 1.3180% and 1.0300%. The reduced correction does not reliably meet the target. This check retains the full input block and does not establish spatial compression.

## Where the method still fails

* **Connected A.** All eight refined spin preparations pass. The 39 subsequent first losses consist of 26 bath and 13 probe failures. At 37 failing branches at least one centered one-gate optimum from the exact input exceeds the guarded limit. An incoming error may help, so that alone is inconclusive. The stronger [adjacent-checkpoint bound](trajectory/README.md#remaining-branch-failures) rules out simultaneous success for nine branches with any single proper contiguous unitary and the measured cut displacement. It leaves multi-gate channel decompositions open.
* **Isolated A.** The controller widened 21 main probes, reducing all 21 true pre-cut errors with median paired ratio .576 despite higher training residuals. It recovered all eight earlier context regressions. It still passes 0/12 high-loss interiors and 42/72 and 20/72 on the published interacting extensions. Among the 165 main misses, 160 are outside the chosen support's optimum and five miss a feasible fit.
* **Test B.** All 34 misses on the nine-site $V=3$ change-mode family were recovered, giving 54/54. The other 12 extra passes were time-sensitive low bridges. All 45 nonzero-depth nominal preservation queries at $V=3$ now touch the scramble. Their scores remain in coverage but do not show preservation under disjoint reads. Strong seven-site and high bridge failures remain.
* **Small-chain information.** Fresh queries are proper intervals and the active gate spans at most six sites. The history may reach seven. On 3,396 of 3,432 mixture calls in the new histories, the moment update has all $4^7$ coordinates. It uses the full exterior operator space in a Schmidt basis. The maximum filter and moment payloads are 256 and 2,048 bytes, maximum observed ages 8 and 13, maximum stored and working bonds 64, and maximum estimated scratch 14,102,528 bytes. Peak process RSS was 161.47 MiB for those sweep runs. The conservative embedded unitarity defect bound is below $2.38\times10^{-13}$. The large-column fallback has no corresponding long-trajectory accuracy guarantee.
* **Reproducibility.** All previous connected grades reproduce. Sixty baseline exports differ bytewise with peak changes below $2.56\times10^{-12}$. The origin of that discrepancy is unresolved. B compares identical input bytes, with 168 target digest differences checked by independent dense conversion. The panel reports document time stops and digest checks.

These data support causal correction for the tested long spin histories. They do not give a convergence theorem, a Markov-length criterion for all channels, or a demonstration at growing system size.
