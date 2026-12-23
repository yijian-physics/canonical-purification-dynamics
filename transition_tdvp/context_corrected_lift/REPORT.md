# Can a local lift find the canonical purification and keep it accurate?

[Algorithm](METHOD.md) · [Replay](README.md) · [Release checks](decision.json) · [Initial plan](PLAN.md) · [Revision](REVISION.md)

**For an isolated low-loss channel, yes on every primary input tested. For long interacting histories, only sometimes.** Training on the purification actually entering a gate raised the low-loss score from 7 to 68 of 68. A short history of local discrepancies reduced coherent drift. The fitted lift still lost half the connected branches. Ranked S-II-P passed every connected branch in this experiment.

| Fresh primary comparison | Inputs | V2 | V2 + correction | New fit | Combined | Ranked S-II-P |
|---|---:|---:|---:|---:|---:|---:|
| A · isolated, low loss | 68 | 7 | 7 | 68 | **68** | 68 |
| A · isolated, intermediate loss | 508 | 21 | 21 | 183 | **183** | 447 |
| A · isolated, total | 576 | 28 | 28 | 251 | **251** | 515 |
| A · connected, all checkpoints | 184 | 22 | 25 | 91 | **92** | 184 |
| B · isolated, nested depths | 240 | 80 | 80 | 115 | **115** | 240 |

Only connected rows can use history. Equal entries for a cold call share one execution. The combined policy preserved every V2 primary pass. Counts include failed and stopped attempts. The score is signed Frobenius error plus reference uncertainty and $2\times10^{-6}$ per input, strictly below 1% at every accepted physical checkpoint. No phase, sign or ancilla alignment is allowed. The [independent audits](audit.py) recompute decisions from the raw traces.

All new splits use cap 32, matching V2. Some exact common inputs already have larger exterior bonds. With **every returned bond** required to be at most 32, V2 and combined respectively pass 25 and 222 in A, 6 and 67 on its low-loss subset, and 65 and 85 in B. Connected lift outputs already meet this stricter condition.

## Isolated gates distinguish existence from fit quality

The physical generator, all-zero preparation, bath mixtures and XX probe follow the [published setup](../cmi_loss_complexity/REPORT.md). The central two sites begin at zero-based $N//2-1$. Exposure is always $1/8$, with $q=(1-e^{-1/4})/2$. Fresh copies of the same hashed MPO enter all arms. The fixed window is four sites in A and in B interiors, six for B bridges. We also score each actual gate support. Low CMI loss means $L_W\le10^{-4}$ nats, high means $L_W\ge .1$. The main grid contains no high-loss probes.

![Fixed-support optimum, fitting accuracy and interaction](isolated/isolated.png)

The observer found 259 primary A cases admitting a four-site gate at target accuracy. Combined passed **251 of those 259**. It missed the other eight through fitting. The remaining 317 were excluded by the measured four-site optimum. No combined primary decision changed at compression. The largest avoidable error occurred at $N=5,V=1,\tau=.5,p=0$. The optimum was .5410% and the returned gate missed at 1.2477%. Its training residual was only .3501%. Even the new residual below 1% missed all eight avoidable failures.

At seven sites, $V=0,\tau=.2,p=.5$, the previous marginal fit had residual $9.38\times10^{-12}$ but missed .115353 of the required displacement outside its training span. **The new pre-cut error is $1.67\times10^{-11}$.** The channel and local marginals supply an approximate outgoing action on the columns of the actual incoming root. The resulting polar fit can move occupied directions the previous training set never saw. A four-site context alone passed 230/576, including all 48 low-loss five-site cases with no halo. Adding overlapping contexts inside the same six-site limit raised that count to 251.

The result transfers beyond orthogonal branches. Among 48 independent product-basis rotations on new interacting inputs, 29 had low loss, root motion at least .02 and branch overlap above .0001. Combined passed 29, V2 passed six and ranked passed 29. Among the 17 with $V\tau\ge1$, the counts were 17, two and 17. Two fresh rounds reproduced the decisions. A [second set](rotation.jsonl.gz) contributed 19 qualifying cases out of 36, with 19 combined passes versus two V2. Short times and strong detuning still limit what this says about highly entangled inputs.

All twelve supplemental high-loss probes had measured four-site optima above 6%. Ranked passed all twelve with general solves. On the 20 unpadded two-copy controls, the lift passed the ten low-loss probes and ranked passed all 20 using its orbit shortcut. The [full Test A records](isolated/README.md) separate these groups, the 64 strong-field cases and the transient controls.

## Feedback reduces coherent drift

For the frozen sequence from the numerical run define $e_k=U_k X^*_{k-1}-X_k^*$ and propagate $\Delta_k=U_k\Delta_{k-1}+e_k$ from zero. Each $U_k$ includes any accepted correction, composed before the sole compression. An independent dense replay without cuts agrees with this recursion at every step. The signed cross term is $\|\Delta_m\|^2-\sum_k\|e_k\|^2$.

![Signed error versus time and decomposition at matched mesh](drift.png)

| Five sites, V = 64, 320 dissipative factors | Guarded peak | Final split error, frozen gates without cuts | Root-sum-square | Net cross term | Share of squared error |
|---|---:|---:|---:|---:|---:|
| V2 | 2.51505% | 2.50983% | .43253% | 6.1122 × 10⁻⁴ | 97.03% |
| Correction only | 2.50965% | 2.50443% | .43231% | 6.0853 × 10⁻⁴ | 97.02% |
| Fit only | .17345% | .16995% | .03220% | 2.7844 × 10⁻⁶ | 96.41% |
| Combined | **.16405%** | **.16048%** | .03299% | **2.4665 × 10⁻⁶** | 95.77% |

The ceiling remained .0025 through $t=.2$. The continuous versus split target discrepancy peaked at .01802%. The combined frozen replay and compressed history differed by at most .03405%. Refitting independently at zero user cutoff gave a .16386% guarded peak. Most of the improvement came from fitting. Relative to fit alone, feedback reduced the cross term by **11.4%** even as the root-sum-square rose slightly. All four arms used the same mesh. Fit and combined had identical supports, cap and depth. V2 used its adaptive supports. [Per-prefix records and summaries](spin.csv) include the no-halo and shorter-memory controls.

The first version reduced all six transfer peaks but missed the predeclared median ratio limit, .9547 versus .95. We kept those results, changed only the feedback calculation and reserved six new interacting trajectories. The revised policy reduced all six new peaks, with median ratio **.9324** to fit alone and **.9303** for the final uncut split error. Its median time ratio was 1.42. The strongest reductions were on five sites. Compared to a correction on the same schedule that discards the carried discrepancy, history helped on five of six, with median error ratio .9906. The added value of past information is modest. [Both decisions](spin.json) retain the initial miss.

## Connected histories and fixed-loss circuits

On the [184 connected branches](trajectory/README.md), 79 combined first failures occurred in spin, eight in the bath and five at the probe. Of 84 branches with low final-probe loss, 76 passed. Of 70 with low four-site loss **throughout** the split history, 67 passed. The remaining three had one-step spin splitting discrepancies of 1.48–1.78%. Ranked evolves the continuous generator, so only the lift has those split prefixes.

Every combined spin gate passed individually on the correct split input. Nevertheless the guarded spin history reached 26.70% on seven sites at $V=4,t=2$. That trajectory includes intermediate-loss steps. The largest combined branch error was 35.30% during bath reconstruction. Even a zero-loss operation can be fitted poorly after a bad preparation. On accurate ranked inputs at seven sites, $V=64,\tau=1/64,p=.5$, the new gate reduced the raw intended-target error from 19.48% to .1475%. That shared-input diagnostic gives no preparation credit.

![Nested circuit errors and cost](scramble/depth.png)

In [Test B](scramble/README.md), all 35 primary gains trace to the same uncoupled corner and its padded extension. The 125 misses were intrinsically out of reach on the actual four-site supports. In particular, fixed six-site bridge loss can coexist with changing four-site loss. The spectator SWAP reproduced the 6/8 reversal from .064085% to 2.28186%. On a separate unpadded nine-site interacting chain, scrambling changed the Schmidt spectra at fixed loss and motion .1863. Its four-site optimum was already 1.519%. All 36 ranked attempts there stopped under the four-second B allowance. This extension gives no matched-accuracy comparison.

## Practical choice

Use the incoming-state fit for short low-loss updates when the local context is affordable. Use feedback when repeated small errors matter. It added one connected pass over fit alone, and 21 branches became less accurate by more than $10^{-6}$. It offers no certified online acceptance test. Ranked was much more reliable on the connected grid, especially when the measured support optimum exceeded tolerance.

Cost depends on the input. On 18 fresh rotated pairs passing both lifts, combined took a median 2.40 times V2 within pairs. On the padded 11-site fixed-marginal control, paired depth 0 to 16 time ratios were 1.15 for combined and 13.37 for ranked. These observations apply only to their matched examples. The fresh A ranked count of 515 includes 54 time nonpasses and seven accuracy losses in the denominator. The published count was 520 with 48 time stops. Separate 16-second retries recovered 35 of the 54. One single-context SVD failure remains a nonpass. No combined primary call stopped.

A next test should increase the allowed depth at fixed width on the 317 support-limited inputs, with a budget-matched control and an independent optimum for each layer. This study establishes transfer on the measured probes and a reduction in drift. It leaves scaling with generic operator entanglement open.
