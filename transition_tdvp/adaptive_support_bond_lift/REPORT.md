# Adaptive local unitary lift | Support, context and compression

[Method and pseudocode](METHOD.md) · [Frozen criteria](PLAN.md) · [Reproduction](README.md) · [Audited decision](decision.json)

**Wider support recovered 125 isolated probes. Keeping additional Schmidt vectors recovered 21 more.** The joint policy retained all previous primary passes across the three inventories and passed the early cost test at the same ceilings as always-wide. Ranked S-II-P still had the best primary coverage. The gains do not establish an efficient solver for long interacting dynamics.

## First attempts

| Inventory | Current lift | Joint lift | Ranked S-II-P | Joint gain over current |
|---|---:|---:|---:|---:|
| A, isolated | 251/576 | **397/576** | 506/576 | +146 |
| A, low-loss subset | 68/68 | 68/68 | 68/68 | 0 |
| A, independent interacting parameters | 4/72 | **38/72** | 58/72 | +34 |
| A, high-loss interiors | 0/12 | 0/12 | 12/12 | 0 |
| A, connected | 92/184 | **119/184** | 184/184 | +27 |
| B, primary isolated | 115/240 | **148/240** | 240/240 | +33 |

Each accepted physical checkpoint must satisfy $\|Y-\sqrt{\rho_{\rm ref}}\|_F+\delta_{\rm ref}+2\times10^{-6}<.01$ with the original conversion and join allowances. The grades include all stops. We reran combined Revised and default ranked on the submitted tensors. Ranked's published 515/576 isolated score became 506/576 with 66 time stops and four accuracy failures. Host load varied. Of the 16 larger isolated probes on which joint alone beat ranked, every ranked miss was a time stop. Across isolated A including extensions, ranked completed 731 projected midpoint calls and 20 orbit calls, with another 79 time stops. In primary B, 120 orbit and 120 general solves passed.

All 34 fresh A gains had motion at least .02 and overlap above .0001. The 64 strong-field scores were 40, 64 and 62. All three methods passed both transients and all 84 rotated controls. The 20 unpadded joins gave 10, 10 and 20 respectively. The primary low and high bins always use the original partition. A larger gate does not relabel a case.

## Which changes earned their cost?

Across all 576 probes the four-site optimum explains 317 of the 325 current misses. That includes 267 misses on the 384 seven- and nine-site probes. A six-site gate is feasible in 274/384. The actual tensor-network pilot and full cold runs both gave 144 and 116 pre-cut passes, falling to 136 and 103 at cap 32. Of 21 compression losses, 16 already had a target tail above 1% on some cut. Restarting from the same uncut action at 48, 64, 80 and 128 recovered 8, 14, 18 and 21. The [pilot](pilot.py) spent 108.41 solver seconds on 396 initial calls, 14.53 on conditional refactorizations and 40.48 on observers excluding preparation.

| Controller on the same 384 | Pass | What the comparison isolates |
|---|---:|---|
| 4/4 at 32 | 94 | Smallest context |
| Current 4/6 or adaptive rank at 4/6 | 114 each | A larger fitting interval helps. Rank alone recovers none. |
| 6/6 at 32 | 224 | Wider support |
| 6/8 at 32 | 239 | Another 15 through context alone |
| .01 trigger at 32 | 235 | 266 wider calls, four missed rescues |
| Adaptive support at 32 | 239 | Same actions as joint before splitting |
| Joint or always-wide at 128 | 260 each | Identical passing cases |

At seven sites the largest permitted context is six. Width-only recovered 125 over current and joint recovered the other 21 with the same uncut gates. Those 21 required both changes. Of the 179 remaining primary misses, 160 were support limited and 19 missed a feasible action before compression. None failed only at the cut.

The actual trigger reproduced its retrospective prediction. Its 650 proposals took 175.51 s. Joint used 580, rejecting 196 at a cost of 46.24 s. Its concurrent aggregate of **199.99 s exceeded always-wide's 166.32 s**. Joint kept a smaller maximum new bond on 129 of the 260 shared passes. Across all 384 that rank was smaller in 130, equal in 221 and larger in 33. The median fell from 64 to 48. Requiring both submitted and final states to obey 128 reduces the 397 primary joint passes to 320. The shared inputs were never recut. At a common whole-state cap of 32, current and joint retain 186 and 206.

[Isolated A](isolated/README.md) gives the full cost table, trigger diagnostics and controls. [Scores](isolated/scores.csv.gz) distinguish inherited exterior bonds, temporary ranks and stored bonds.

![Coverage, trigger and rank comparisons](isolated/isolated.png)

## When adaptation is faster

All 12 previously unused early interacting preparations passed twice for both joint and always-wide. With reversed order in fresh processes the median of the per-input ratios of summed times was **0.653**, range 0.532–1.742. The two round medians were 0.655 and 0.668. Pooled cost fell from 21.84 to 18.99 s, a 13.1% reduction. Nine inputs stopped at 6/6 and all nine saved time. Three retried at 6/8 and all three cost more. Both arms meet the same guarded 1% target. Their actual errors differ. The largest guarded error was below .22% for either arm. This restricted timing result satisfies the preregistered cost criterion. The larger grid shows why a general speed claim would be unwarranted.

![Fresh process ratios, cap sweep, high-loss plane and fixed-time drift](diagnostics.png)

## Two limits of local fitting

**An incorrect target can have a small training residual.** Nine high-loss interiors permit a six-site gate. With no room for an extra halo, the training residual on all twelve was .538–.708%, yet the predicted amplitude missed the true target by 1.387–1.442%. In [a common exterior gauge](interior.json), the exact target component outside the incoming and predicted column span alone was 1.167–1.248%. The incoming columns are in this span and the compact gate leaves its complement unchanged. This gives a lower bound on that fit's error. Refitting offline with exact target columns reproduced the six-site optimum. The production pre-cut errors were 1.593–1.692%. No rank increase can fix this gate.

**Errors accumulate along a path.** For the [184 connected branches](trajectory/README.md), all 27 gains came at seven sites. Joint first failed 59 times in spin and six at the probe. It passed 80 of the 84 branches whose last probe had low fixed loss, and 67/70 with low fixed loss throughout. Eight shared preparations were charged once per producer. A cold joint probe on ranked-produced inputs passed 158/184, versus 128/184 for a cold current probe.

The five-site witness with 320 dissipative factors gave .164% endpoint error for both lifts. At seven sites and $V=4,T=2$ the original mesh gave 26.64% current and 6.33% joint. Refinement reduced splitting error, yet the sum of losses over the selected windows stayed near .12 nats. The sum of square roots grew. The replay below uses the same accepted gates on an untruncated observer state, so it measures the direct effect of cuts conditional on those gates.

| Maximum step | Max selected loss | Sum | Sum of square roots | Splitting error | Uncut vs split reference | Joint vs continuous |
|---:|---:|---:|---:|---:|---:|---:|
| .05 | .001323 | .1213 | 4.97 | 1.067% | 6.530% | 6.330% |
| .025 | .000668 | .1239 | 7.12 | .265% | 6.586% | 6.521% |
| .0125 | .000335 | .1256 | 10.19 | .066% | 6.627% | 6.603% |

The finest selected maximum still exceeds the low-loss cutoff. The uncut versus compressed difference at the endpoint reached .382% on that mesh. The additional $V=1.15,T=.63$ and $V=2.7,T=1.1$ trajectories missed on all three meshes, with finest joint errors of 1.745% and 4.851%. [Every split factor](mesh/) and the [mesh summary](mesh.csv) record these failures. The next experiment should test a better target predictor and cancellation of successive signed errors at a fixed time.

![Selected widths, retained ranks and signed error over time](trajectory/spin.png)

## Scrambling and locality

All 33 primary B gains occurred on low-loss bridges. Joint passed 148 of 150 low-loss cases and none in the two other bins. It exceeded four seconds on 44 inputs, including two low-loss bridges. After counting those stops first, 29 misses were support limited and 19 were fit failures. Ranked passed all 240. Timings cluster by seed and physical preparation. Nested depths share their baseline.

On the separate unpadded nine-site $V=3$ construction joint passed all 72 original and new inputs. The four-site optimum excluded current and ranked ran out of time on all 72. These inputs inherited bonds above 128. Widening crossed the nominal preservation boundary in 30 nonzero-depth runs. Those rows stay in the inventory without a preservation claim. The farther-out, disjoint control passed 18/18. At $V=3.25$ the internal Schmidt spectra changed and all three solvers reached matched accuracy on some sequences. Current and joint passed 36/36, ranked 25/36. See [Test B](scramble/README.md) for the spectator controls, actual query unions, conversion checks and matched timing ranges.

![Matched solver cost over nested depths](scramble/depth.png)

## Numerical qualifications

The scored A inputs agreed byte-for-byte across methods. A separate offline exterior-bond reconstruction differed on 232 inputs. Both catalogs are retained. Only digest-matched copies were used for rank reporting. Within each B timing comparison the submitted tensors matched across methods. Some separate coverage and timing conversions produced different MPO bytes for the same dense root. The reconstruction errors were below $10^{-13}$.

The cap-32 pilot and fixed validation arm agreed on every pre-cut error and every decision. In [17 nine-site misses](ties.json) the post-cut errors differed by more than $10^{-8}$, at most $2.40\times10^{-5}$. All 17 had a tied 32nd and 33rd singular value to within $8\times10^{-16}$. Rotating the tied pair kept the immediate discarded norm unchanged to $10^{-12}$ but changed downstream errors. This demonstrates sensitivity to subspace choice without uniquely identifying the cause of the replay differences. No observer intervention replaced a graded attempt.
