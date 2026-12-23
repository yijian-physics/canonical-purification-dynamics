# Can a local lift predict the signed root and limit drift?

**Yes for the two measured improvements. The long interacting trajectories still miss 1%.** On 41 previously unseen feasible probes, the new predictor reduced true pre-cut action error in every case. Adding signed feedback reduced the median paired endpoint error by a further 20.9% at matched six-site geometry. With adaptive geometry just **one of six** new histories stayed below 1% at every checkpoint. The joint lift costs more than the published lift on all three primary inventories.

[Release checks](decision.json) · [Frozen plan](PLAN.md) · [Method and pseudocode](METHOD.md) · [Reproduction](README.md) · [Isolated A](isolated/README.md) · [Connected A](trajectory/README.md) · [Scrambling B](scramble/README.md)

## What passed

All three columns are **fresh first attempts**. A pass requires completion and global signed Frobenius error plus the reference margin and $2\times10^{-6}$ strictly below .01 at every accepted checkpoint. Conversion, rotation and join allowances are included where applicable. Stops and unresolved grades count against coverage. Subsets overlap their parents.

| Inventory | Published Adaptive | Joint lift | Ranked S-II-P |
|---|---:|---:|---:|
| A, isolated main | 397/576 | **403/576** | 515/576 |
| A, low-loss subset | 68/68 | **68/68** | 68/68 |
| A, high-loss interiors | 0/12 | **0/12** | 12/12 |
| A, previous interacting grid | 38/72 | **41/72** | 56/72 |
| A, new interacting grid | 4/72 | **20/72** | 72/72 |
| A, new feasible subset | 4/41 | **20/41** | 41/41 |
| A, connected | 119/184 | **130/184** | 184/184 |
| B, isolated primary | 150/240 | **146/240** | 240/240 |

The source archive reported ranked counts of 506 main and 58 previous interacting, and Adaptive 148 on B. We retained fresh budget outcomes. All 830 previously published isolated A inputs matched their hashes and the Adaptive pre- and post-cut errors reproduced exactly. The [extension tables](isolated/README.md) keep field, transient, rotation and bridge cases separate. All 184 connected branches start from each method's own spin preparation. Common physical endpoint grades give the same counts. Ranked evolves the spin continuously and has no lift-factor checkpoints.

## Where the predictor helped

The original 12 high-loss failures reproduced before development. The training residual ranged from .538% to .708%, yet the true pre-cut error was 1.593–1.692%. The true target outside the fitted span alone contributed 1.167–1.248%. Nine optima allowed success at width six. We changed the predicted directions using supported local linear response followed by a single marginal correction. The same compact polar still determines which paired unitary acts.

The new seven-site grid has 72 moving, overlapping probes, half in rotated bases. At matched 6/6, 41 meet the frozen feasibility, motion and overlap requirements. All 41 improved before compression with a median paired ratio **.722**, range .511–.889. Adaptive selection used the same geometry here. The other 31 also improved but their six-site optima precluded success. The following are medians of individual errors on the 41 eligible inputs. The middle rows are [additional offline ablations](linear.json.gz).

| Target at 6/6 | True target error | Training | Outside span | Exact-input pre-cut |
|---|---:|---:|---:|---:|
| Published | 1.240% | .584% | 1.049% | 1.453% |
| Linear response alone | 1.016% | .650% | .896% | 1.253% |
| Published plus marginal step | .832% | .575% | .692% | 1.193% |
| Linear response plus marginal step | **.587%** | .642% | **.497%** | **1.002%** |

The median excess over optimum fell from .611% to .171%. Numerical-input medians agree with the exact-input pre-cut column to the shown precision. The maximum joint cut displacement was .0292% and no pass changed at the cut. The observer kept the exterior complement and verified a true-column polar. All 84 mapped marginals were full rank. The support cutoff sensitivity test had zero effect and a relative denominator shift of $10^{-8}$ moved the response by at most $2.68\times10^{-8}$. The [response tests](solver_test.py) cover deficient inputs separately. Across the 12 high-loss cases median pre-cut error fell from 1.633% to 1.184%, still above target in **all twelve**.

![Target error, training, true action, optimum and measured solver cost](isolated/isolated.png)

## Does feedback add value?

The published controller remembers a reduced density discrepancy. It can miss amplitude directions that change the exterior Gram matrix. The new controller carries a single signed residual projected onto a boundary bond. A shifted window can act on that bond. Both controllers have the same three-step horizon, support limits and split ceilings. The matched comparison fixes 6/6 throughout. Adaptive comparisons allow the frozen controller to choose again. No exact state is used online.

**Endpoint signed error against the split reference**, in percent, on all six unseen adaptive paths at step ceiling .025. The last column grades the peak across both split prefixes and continuous clocks, including the guard.

| V, T | Adaptive | Predictor only | Feedback only | Joint | Joint peak |
|---|---:|---:|---:|---:|---:|
| .85, .57 | 1.213 | .722 | 1.377 | .727 | **.751** |
| 1.40, .72 | 2.232 | 1.543 | 2.483 | 1.301 | 1.303 |
| 1.95, .83 | 3.321 | 2.847 | 3.459 | 2.278 | 2.279 |
| 2.32, .93 | 4.084 | 3.762 | 4.013 | 2.971 | 2.972 |
| 3.12, 1.04 | 4.363 | 4.097 | 4.017 | 3.179 | 3.179 |
| 3.70, 1.25 | 4.971 | 4.667 | 4.334 | 3.535 | 3.535 |

| Joint divided by comparator | Improved | Median paired ratio | Range |
|---|---:|---:|---:|
| Fixed 6/6 vs published target and feedback | 6/6 | .693 | .404–.725 |
| Fixed 6/6 vs predictor only | 6/6 | .791 | .756–.921 |
| Adaptive joint vs published Adaptive | 6/6 | .699 | .583–.729 |
| Adaptive vs predictor only | 5/6 | .795 | .757–1.007 |

The adaptive feedback slightly worsened the weakest interaction. Among all 184 connected branches the factorial counts were 119, 130, 119 and 130 respectively. **Prediction accounted for all 11 recovered branches.** Joint first failed during spin preparation on 49, in the bath on four and at the probe on one. [Shared imperfect inputs](trajectory/README.md) are separate diagnostics. They never replace a failed prefix.

### Coherence versus individual errors

For the same accepted gates, replay without truncation and compare to the exact split root. Let $R$ denote the root-sum-square of exact-input one-step errors and $C=\|\Delta\|^2-R^2$ the signed cross term. Medians across the six adaptive paths are computed column by column.

| Arm | Replay error | R | C × 1000 | Cross fraction | Replay / R |
|---|---:|---:|---:|---:|---:|
| Adaptive | 3.709% | 1.543% | 1.151 | 82.9% | 2.42 |
| Predictor only | 3.348% | .739% | 1.087 | 95.0% | 4.51 |
| Feedback only | 3.744% | 1.407% | 1.198 | 85.3% | 2.61 |
| Joint | 2.670% | .809% | .659 | 90.7% | 3.28 |

The absolute cross term and replay error both fell relative to prediction alone. **Individual errors grew.** The median paired increase in $R$ was 9.0% adaptively and 9.6% at fixed 6/6. At fixed geometry the maximum single-step error grew by 51.6% in the median. A decrease in the cross fraction alone could therefore mislead. Relative to published Adaptive the joint method reduced $R$ by 45.3% adaptively, yet its replay-to-$R$ ratio increased. Coherent accumulation remains substantial.

At saving time, the median across paths of the within-path median directional cosine was .283 for joint and .0225 for the density-derived tangent in predictor only. Every non-negligible joint estimate whose link next became internal had a positive cosine with the true desired-minus-realized amplitude at saving time (241/241 adaptive, 216/216 fixed). These correlated observations test direction on a selected subset. The factorial endpoint comparison tests whether acting on the estimate actually helped.

![Transported errors and signed cross terms over time, mesh refinement and held-out effects](drift.png)

## Refining the mesh does not remove drift

For seven spins at $V=4,T=2$, smaller steps lower splitting error while the joint continuous endpoint moves away from 1%. The last four columns refer to joint. The peak includes every physical checkpoint.

| Step ceiling | Splitting | Adaptive continuous | Joint continuous | Joint peak | Replay | R | Cross fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| .05 | 1.067% | 6.330% | 4.763% | 4.883% | 4.895% | 1.812% | 86.3% |
| .025 | .265% | 6.521% | 4.863% | 4.914% | 4.963% | 1.315% | 93.0% |
| .0125 | .066% | 6.603% | 4.909% | 4.923% | 5.060% | .969% | 96.3% |

On the finest mesh the reproduced Adaptive replay was 6.626% versus $R=1.381\%$, cross fraction 95.7%. Joint reduced $C$ from .004200 to .002467 while replay divided by $R$ rose from 4.80 to 5.22. Peak selected loss was $3.35\times10^{-4}$ nats, above the low cutoff. Joint's final state was 1.336% from its uncut replay. This vector displacement is appreciable even though their errors against the split reference differ by only .137 percentage points.

At .05 the joint continuous endpoint was 4.761% in an independent refit with truncation disabled and 4.763% with the normal tiers. Against the split reference the refit gave 4.878%, the fixed-gate replay 4.895%, and the retained state 4.883%. Direct compression and changes to later gates have different effects. Without feedback the new predictor gave 6.499% continuous error, with only instantaneous feedback 6.228%, and with published feedback 6.200%. The [mesh table](mesh.csv) includes 118 paths with six auxiliary refits and peak and endpoint measures. A [separate replay](legacy.csv) checks the older fixed-context comparator on the same ten published meshes. The largest discrepancy between the independent vector recursion and the uncut replay was $1.4\times10^{-14}$.

At $(V,T)=(1.15,.63)$ joint passed at .05 and .025, then failed at .0125 with a 1.344% peak. At $(2.7,1.1)$ all three failed. The five-site control passed 320 mixtures with a .0737% peak. The connected seven-site $V=.5,T=2$ endpoint also missed at 1.490%.

### Sustained small CMI loss

Two additional seven-site searches held $T=.25$ fixed at ceiling .0025. Both stayed in the low bin for every one of 606 mixtures, on both fixed four-site and selected supports. Loss is in nats. Sums are over the whole path.

| V | Support | Max loss | Sum of losses | Sum of square roots | Joint peak |
|---|---|---:|---:|---:|---:|
| .45 | Fixed | .00003538 | .002233 | .7233 | .215% |
| .45 | Selected | .00000496 | .000329 | .3469 | .215% |
| 1.4 | Fixed | .00007639 | .005129 | 1.2481 | .250% |
| 1.4 | Selected | .00001191 | .001688 | .7991 | .250% |

These are short histories. None of the six longer holdouts was low throughout. On connected A, joint passed 80/84 with low fixed final-probe loss and 67/70 low throughout. The latter three misses had large splitting errors already. The selected-window low-throughout count was 76/80. The one-step CMI inequality supplies no comparable end-to-end guarantee.

![Connected spin and resource comparisons](trajectory/spin.png)

## Failures of adaptive selection and cost

Eight of the 47 main probes that switched from 6/8 to 6/6 lost a pass. All eight were nine-site cases. In the separate B transfer at $V=3$, change mode, the new predictor reduced median training residual from .476% to .305% while the adaptively chosen true pre-cut error rose from .499% to 1.071%. **Joint passed 6/18, Adaptive 15/18 and ranked 0/18** under the four-second limit. All 18 joint calls stopped widening at 6/6. At $V=3.25$ both lifts passed all 36 new unpadded cases. A useful next experiment would test whether the size of the marginal correction identifies when extra context is needed, then validate on new seeds.

On B primary, four losses came from timeouts in one low-bridge sequence. Joint had 44 budget stops, 31 support failures and 19 fit failures. Adaptive had 1, 70 and 19. Among the 30 strong seven-site primary exposures, all pre-cut errors fell and none passed. The [scramble analysis](scramble/README.md) removes the preservation claim on 45 published-lift exposures where a query reached the scramble and includes disjoint farther controls. Depths share a seeded circuit. The additional 168 inputs gave 161, 156 and 88 passes in the same column order as the first table.

![Scrambling results grouped by preparation, sequence and cost](scramble/scrambling.png)

## Release accounting

| First attempts | Adaptive s | Joint s | Ranked s | Joint / Adaptive | Gained / lost |
|---|---:|---:|---:|---:|---:|
| A main | 143.71 | 228.67 | 899.76 | 1.59 | 14 / 8 |
| A connected | 29.39 | 45.03 | 77.81 | 1.53 | 11 / 0 |
| B primary | 252.15 | 452.79 | 34.40 | 1.80 | 0 / 4 |

The [registered criteria](PLAN.md) allow 3%, 5% and 5% paired regressions, net drops of two, five and five percentage points and a cost ratio of three. All passed. Timing includes rejected work under varying concurrent load. These observations support no speed claim. No primary process hit its memory limit. Peak measured RSS across the campaigns was 1084.1 MiB. The 128 split limit covers new bonds. Some inputs already had bond 256. Per-panel reports give inherited bonds, temporary ranks, observation costs and stopped attempts.

Ranked used 522 completed general midpoint solves on main A, with 54 timeouts and seven completed misses. Across all 902 isolated A inputs, 812 midpoint solves and 20 join orbit calls completed. Connected A logged 355 midpoint and 194 site channel steps in addition to continuous spin evolution. Primary B used 120 midpoint and 120 orbit solves. Treating the orbit cases as general projected solves would distort the cost comparison.

These are deterministic transfer tests with six parameter pairs and clustered seeds. Reported ranges describe those cases. Repeated depths and shared prefixes are dependent. Changes in timing can alter thresholded coverage. All paired B input digests agreed. The [lineage check](scramble/README.md) recovered all 420 old and fresh variants on the affected extensions. On connected A, 43 Adaptive exports differed bytewise from the prior archive for an unresolved reason. The maximum full-path peak change was $2.42\times10^{-10}$ and no grades changed. Fresh paired transfers use the same exported bytes. The [audit](audit.py) verifies the frozen policy, inventory, numerical identities and release decision. No tuning followed validation.
