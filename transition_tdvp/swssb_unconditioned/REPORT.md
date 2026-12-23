# SWSSB lifts without a global parity record

**A short Markov length helps. A divergent Markov length alone does not force an expensive lift.** In a matched scan on 8–16 sites through time 1, the simple plane rotation needed 5–6 sites for a fair product and the entire ring for the original single-seed ensemble. A second rotation fitted from exactly the same local inputs needed just 4–6 sites for **either** ensemble. Both rotations needed the entire ring for a control in which the first local clock erased information about the opposite site.

The difference has a one-clock explanation. The polar gate's squared error on a canonical input is bounded by twice the **ordinary conditional mutual information lost** by that clock, up to the numerical floor. Correlations conserved by the clock may contribute to the state's Markov length while contributing zero to this loss. [Proof and a complementary lower bound](bounds.md) · [Markov lengths of the ring families](theory.md) · [Reproduction](reproduce.md)

![Ordinary CMI and one-clock errors on 16 sites with first passing widths across five sizes](results/comparison.png)

## What changed

The [earlier study](../swssb_conditional/REPORT.md) used charge labels on tensor bonds, restricted reference spaces and separate four-word rotations conditioned on the support charge. Its accuracy results apply to that algorithm. They cannot isolate what an ordinary local fit can do without the additional structure.

Here each site has one binary variable. The [reference](reference.py) evolves all $2^N$ words on a periodic ring. We neither select words by their parity nor store a parity register, project the result into a sector, label virtual bonds or condition the observer on any charge. Both [gates](lift.py) receive just the current window marginal and a physical eight-by-eight channel. The [MPS implementation](plain_mps.py) uses ordinary SVD on unrestricted real tensors. A physical symmetry can still be present in the state or in the kernel.

Each center $j$ has rate one. Its support is $S=(j-1,j,j+1)$. With probability $1-\alpha$ the first two bits are replaced by their XOR and zero. Otherwise the scramble keeps 000 and uniformly mixes the allowed nonzero triples according to the [original transition table](../swssb_tables.py). The channel for exposure $h$ is $K_h=\exp(h[(1-\alpha)A\otimes I+\alpha D-I])$. We use the [SWSSB process of Zhang](https://arxiv.org/html/2605.29113v1). The tested rates .05, .44 and .80 span the reported absorbing regime, vicinity of the transition and active regime. **The bulk phase label does not classify these finite-time Markov lengths.**

## Inputs and the ordinary diagnostic

$B$ includes the neighboring sites on both sides of $S$. $E$ includes **every other site**, even when only one remains. We compute $I(S:E\mid B)$ in nats by relative entropy. We also measure the singleton version, the CMI after one additional exact channel of exposure .125, and the signed error of each gate on the exact root.

| Input | Physical preparation | Initial triple CMI for a centered window with a nonempty exterior |
|---|---|---:|
| Fair product (`iid`) | Independent fair bits | 0 |
| Biased seed (`edges`) | One Bernoulli(.25) bit in zeros, then random edge flips | 0.130812 |
| Single seed (`seeded`) | One definite defect in zeros, then the same random edge flips | 0.693147 |
| Distant pair (`pair`) | A fair bit at zero and a noisy copy opposite it, 90% agreement, all other sites independent and fair | 0.368064 when the copy is outside |
| Dimers (`dimers`) | Disjoint independent pairs, each 00 or 11 with equal probabilities | 0 once the buffer covers each cut pair |

Each edge flip independently toggles both endpoints with probability one half. We discard the outcomes. With a definite defect this prepares the **original uniform-odd law** without measuring or recording the global sign. With a biased seed all configurations have positive mass. Replacing the seed by a fair coin gives the fair product. All three preparations agree on **every proper marginal** initially. The distant pair is an additional control that changes the initial state and introduces no global parity restriction.

For any bounded time interval, the [ring-family argument](theory.md) gives exponential screening for the fair product and a positive limiting lower bound on the ordinary CMI for both edge preparations as the buffers and exterior grow. The proof uses the physical symmetry analytically. All three laws have the **same local weak limit**. The distinction requires retaining the whole exterior of each ring before taking large size. It concerns fixed finite times and leaves steady-state scaling open.

## Two fits from the same marginal

For an occupied buffer word $b$, contract the current **signed** amplitude squared to get $p=P(S\mid b)$. Write $u=\sqrt p$, $q=K_hp$ and $v=\sqrt q$. Both turns send $u$ to $v$ and leave $b$ in place.

- **Plane** takes the shortest rotation in the span of $u,v$ and fixes its orthogonal complement. It can mix physical components even though the kernel does not.
- **Polar** takes the orthogonal factor of $\operatorname{diag}(q)^{-1/2}K_h\operatorname{diag}(p)^{1/2}$. This uses the entire local transition table to determine how all other directions rotate. The SVD needs no labels. The fit uses a $10^{-24}$ conditional probability floor followed by a plane correction on the original vectors. Both prescriptions give empty buffers the identity.

For the exact incoming canonical root, both errors are bounded by $2\sqrt{I(S:E\mid B)}$. The polar error has the stronger bound $\sqrt{2\Delta I}$ in the zero-floor limit, where $\Delta I$ is the CMI decrease. [Derivation, finite-floor correction and limits of the estimate](bounds.md). These are local estimates. The actual trajectories use feedback from their own signed amplitude.

### One exact clock at time 1

Here $N=16$, $\alpha=.44$, center zero, three sites on each side, $W=9$ and $h=.125$. The last column minimizes over all rotations that leave the buffer fixed, using the full input and target for this diagnostic only.

| Input | Triple CMI | CMI loss | Plane error | Polar error | Best with fixed buffer |
|---|---:|---:|---:|---:|---:|
| Fair product | 0.00000216 | 2.44 × 10⁻⁷ | 0.0000744 | 0.0000755 | 0.0000669 |
| Biased seed | 0.130709 | 2.44 × 10⁻⁷ | 0.006470 | 0.0000755 | 0.0000685 |
| Single seed | 0.692730 | 2.44 × 10⁻⁷ | 0.017676 | 0.0000755 | 0.0000715 |
| Dimers | 0.653065 | 0.001018 | 0.016246 | 0.005214 | 0.004724 |

At time zero on the single-seed input the same clock has zero CMI loss, plane error .02339 and polar error below $2\times10^{-15}$. The original dimer law starts screened once a cut pair is covered. It develops substantial CMI on these finite rings. Its width-nine trajectory through time 1 misses badly for both gates (.69046 and .42224). We do not assign it an asymptotic Markov length from these sizes.

[Product, biased seed and dimer diagnostics](results/locality.csv) · [Single-seed diagnostics](results/seeded_locality.csv) · [Distant-pair diagnostics](results/pair_locality.csv)

## Connected evolution

One time step visits each clock in increasing and then decreasing order with $h=\Delta t/2$ per visit. The target is the **continuous-time** root from sparse Poisson uniformization of the unsplit generator. The primary score is the maximum $\|x(t)-\sqrt{P_{\rm CT}(t)}\|_2$ at time zero and every completed interval, without adjusting phase or signs. The threshold is .01. This is a global signed Frobenius error on the diagonal purification. The reference never supplies a gate.

### First passing width through time 1

We scanned $N=8,10,12,14,16$ at $\Delta t=.25$ and all three rates. Each width $W=3+L+R$ uses $L=R$ or $L=R+1$. Every smaller integer width in that convention was tried. The ranges below cover all 15 combinations of rate and size.

| Input | Plane | Polar |
|---|---:|---:|
| Fair product | 5–6 | 4–6 |
| Biased seed | $N$ | 4–6 |
| Original single seed | $N$ | 4–6 |
| Distant pair | $N$ | $N$ |

For the two edge preparations every proper width had peak plane error above .0416. At $N=16,\alpha=.44,W=9$ the peaks for fair, biased and single seed were .002700, .148105 and .425825. Polar gave .002704 for all three. Halving the step reduced the fair and biased polar peaks to .000879. The biased plane error remained .14826. The [full width scan](results/widths.csv) and [step refinement](results/summary.csv) separate this failure from integration bias.

**When the clock removes distant information**, the conclusion changes. At time zero for the distant pair, any unitary omitting the opposite site has minimum error .06464, .06451 and .06183 at the three rates in order for the first exposure .125. This follows from the two remote Schmidt coefficients and holds even if the unitary changes the entire buffer. Both balanced fits also missed at the first completed interval at every proper width. The [measured interval errors](results/pair_widths.csv) are separate from the [one-clock lower bound](bounds.md#a-lower-bound-with-no-symmetry-constraint). We make no lower-bound claim for a circuit free to reorganize the clocks.

### Longer times

At $N=16$, step .25 and a directional window of six sites to the left and four to the right ($W=13$), the peak errors through time 8 were

| $\alpha$ | Fair plane | Biased plane | Single plane | Fair polar | Biased polar | Single polar |
|---|---:|---:|---:|---:|---:|---:|
| .05 | .00984 | 1.40718 | 1.38427 | .01099 | .01034 | .00849 |
| .44 | .02242 | .84244 | 1.20319 | .02171 | .02066 | .01088 |
| .80 | .01682 | .10725 | .50016 | .01635 | .01571 | .01300 |

A width sufficient through time 1 need not remain sufficient through time 8. At .05 the fair plane run with the same total width split evenly reached .01420. At $\alpha=1$ the fair and both edge laws are stationary, including the two with divergent length. The identity suffices. The [broader grid](results/summary.csv) includes changing dimer and Bernoulli(.25) controls at that rate. [All grid endpoints](results/trajectories.csv) · [Width 9 and both width-13 layouts](results/long_time.csv)

## Larger rings with plain tensors

The following are **sampled peak estimates** through time 1 for width 9, cap 16 and step .125. Each scored root evolved from time zero. The scoring population MPS used cap 24 and step .03125. All peaks occurred at the final observation.

| Sites | $\alpha$ | Fair plane | Biased plane | Fair polar | Biased polar |
|---:|---:|---:|---:|---:|---:|
| 32 | .05 | .001206 | .306865 | .001205 | .001423 |
| 32 | .44 | .001082 | .203903 | .001095 | .003661 |
| 32 | .80 | .001386 | .081891 | .001398 | .001515 |
| 64 | .05 | .001567 | .364736 | .001571 | .001989 |

An independent cap-16, step-.0625 population calculation gave the same pass/fail classifications. The two references differed by up to .005225. At the two largest shifts we repeated the biased polar endpoint against a cap-32, step-.015625 reference. At 64 sites and .05 the estimate was .001974 with sampling interval [.001962, .001986] and reference shift .000533. At 32 sites and .44 it was .002634 [.002594, .002675] with shift .002193. The latter reference change is comparable to the measured error. **These intervals describe sampling only.** No material negative-prefix repairs occurred in the finer scores. The coarser observer required some repairs when scoring two large failing plane trajectories. [Every endpoint, uncertainty and cut losses](results/mps.csv) · [Reference refinement](results/mps_refinement.csv) · [Scoring details](reproduce.md)

A capped train stores $O(N\chi^2)$ entries. The direct gate gathers $O(2^W\chi^2)$ entries and evaluates $2^{W-3}$ eight-dimensional fits. Relocating the periodic cut adds SVDs. At fixed caps and widths this supports a practical comparison of locality. Finite scans establish no asymptotic complexity separation.

## Relation to the fermion pump

For the [vacuum fermion pump](../local_lift_comparison/pump_gaussian.md), a range-six Gaussian trajectory through time 8 on 256 sites had peak signed error .004627 with onsite gain and .78780 without. There the dark mode changes the spatial decay of the required angle kernel. For SWSSB, a long-range constraint can instead survive every update. The two studies support screening as a useful guide to the range of a lift. The SWSSB polar control rules out a converse based solely on the state's ordinary Markov length.
