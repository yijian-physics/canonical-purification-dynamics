# Independent checks on 16, 24 and 32 spins

The larger-ring study separates preparation accuracy from the availability of a trajectory reference. All formulas in this document are confined to preparation or independent validation. The solvers receive only the common spatial tensors, geometry and channel.

## Thermal preparation

For $J=0$ the unbiased factor is a product of $e^{0.175 Z}$. For $J=0.5$ the [imaginary-time code](large_prep.py) evolves the identity from 0 to $1/2$ with generator $-K=A+B$. Here $A=0.35\sum_i Z_i$ and $B=J\sum_i(X_iX_{i+1}+0.2X_iX_{i+2})$. All terms commute with global parity because every flip term contains two $X$ operators. They need not commute with each other between groups.

A symmetric elementary step is $S_2(h)=e^{hA/2}e^{hB}e^{hA/2}$. In the $X$ basis on physical rows, the bulk interaction exponential is diagonal with a transfer index storing the last two spin values. A second transfer retains the first two values to include the three closing interactions $(N-1,0),(N-2,0),(N-1,1)$. Each transfer is followed by an MPO Schmidt sweep with its relative discarded norm budget shared in quadrature over cuts. The two recursive refinements use

$$
S_r(h)=S_{r-2}(c_r h)^2 S_{r-2}((1-4c_r)h) S_{r-2}(c_r h)^2,\qquad
c_r=(4-4^{1/(r-1)})^{-1},\quad r=4,6.
$$

The three resolutions use two fourth-order steps with $10^{-6}$ tolerance, three fourth-order steps with $3\times10^{-7}$ tolerance, then a sixth-order step with $10^{-7}$ tolerance. Each approximation $T$ to $e^{-K/2}$ is multiplied by $aI+bP$ with $a,b=(\sqrt{1+\eta}\pm\sqrt{1-\eta})/2$. Its squared norm gives the partition function. A separate contraction of $\langle T,T\rangle+\eta\langle T,PT\rangle$ checks this normalization. For the field-only state the exact value is $(2\cosh(0.35))^N(1+\eta\tanh(0.35)^N)$.

The final interacting root is symmetrized, rounded at relative budget $10^{-5}$ and normalized. The uncertainty estimate adds its measured displacement, twice the last change between normalized resolutions and $2\times10^{-7}$. This is a convergence estimate. No rigorous bound on the Trotter error is assumed.

| $N$ | Final bonds at $J=0.5$, $\eta=0$ / $0.9$ | Largest last root change | Largest relative partition change | Largest input allowance |
|---:|---:|---:|---:|---:|
| 16 | 47 / 92 | 5.56e-6 | 6.09e-6 | 1.88e-5 |
| 24 | 47 / 94 | 6.78e-6 | 9.03e-6 | 2.15e-5 |
| 32 | 47 / 94 | 7.77e-6 | 1.21e-5 | 2.41e-5 |

Values are rounded upward. The $J=0$ inputs have bonds one and two. On [eight](data/large_prep8.json) and [ten](data/large_prep10.json) spins the same procedure agreed with the independently diagonalized roots within $8.95\times10^{-7}$ before the output round and $8.44\times10^{-6}$ afterward. The relative partition discrepancies at the finest resolution were below $10^{-6}$. These small-size calculations are validation controls. The timed small-size runs use the separate dense preparation route. Logs for [16](data/prep16.json), [24](data/prep24.json) and [32](data/prep32.json) record all levels and hashes of the identical A and B input files.

## Exact tensor references at $J=0$

Let $v=(1+\mu,1-\mu)/2$ and $u=(v_0,-v_1)$ for $\mu=\tanh(0.35)$. The diagonal input probabilities are the two products $(v^{\otimes N}+\eta u^{\otimes N})/(1+\eta\mu^N)$.

**Model A.** The [observer](large.py) advances each product under the elementary two-state transition. At any channel index the visited prefix and unvisited suffix have each seen a uniform number of flips. For an individual string the two products therefore depend on just its two population counts. A diagonal root MPO counts ones forward through the prefix and backward through the suffix. Its central connector holds the positive square roots of the string probabilities. This construction retains every configuration. For an entropy, multiply each probability weight by its binomial multiplicity. For a marginal on $w$ sites the traced signed factors supply $\mu^{N-w}$. Every elementary output through layer 20 is available for both biases. At $\eta=0.9$ the first five width-five losses are approximately 0.35661, 0.09628, 0.02881, 0.00888 and 0.00277 nats. Only the first map reaches 0.1 nat in all 20 layers.

**Model B.** At $\eta=0$ the initial product and first complete matching factor into independent pairs. The observer applies the full coherent operator on each acted-on pair and uses its positive two-site root. This covers all $N/2$ maps through the first layer. At $\eta=0.9$ only the first output is covered. Conditioning on the untouched spins' parity leaves a positive active pair matrix for each of two signs. The sum and difference of the resulting pair roots multiply product factors for the untouched spins. The rest of this path is ungraded. Neither preparation convergence nor agreement between the solvers substitutes for an evolved target on any $J=0.5$ large ring. Those records have only a prepared input with its uncertainty.

[Reference comparisons](data/large/validation.json) cover 731 overlapping outputs at eight and ten spins, with maximum root difference $3.72\times10^{-8}$ against saved physical roots, CMI loss difference $1.47\times10^{-14}$ nats and parity difference below $10^{-14}$. The large-ring observer uses a root allowance of $2\times10^{-7}$ on these independently constructed outputs.

## Why the first biased map needs the full ring

The [first-map diagnostic](large_windows.py) covers both channels at $J=0$ and both biases. All spectators are exchangeable at this input. Group the spectators inside and outside the doubled window by their parity $u,v=\pm1$. The normalized weighted vectors within either set have disjoint support for different signs. For $k$ spectators the norm of a parity component is $g(k,s)=\sqrt{(1+s\mu^k)/2}$. If $a$ is the number of active spins, the unfolded root has a reduced representation with row block $u$ and column $v$,

$$
 M_{u,v}=g(w-a,u)\,g(N-w,v)\,\mathrm{vec}\left(\sqrt{\rho_A^{uv}}\right).
$$

Here $\rho_A^s$ is the unnormalized active density block for fixed spectator sign $s$. The incoming block is $(I+\eta s P_A)\operatorname{diag}(v_{\rm spin})^{\otimes a}/(1+\eta\mu^N)$, where $v_{\rm spin}$ is the one-spin distribution above. Apply the actual local channel to that block to obtain the target. The spectator basis changes preserve the polar optimum, verified by full unfolding on eight spins. For the fixed-width fits the actual local predictor and MPO splitter operate on the prepared input. An independently expanded doubled window measures the pre-split error, and an additional $10^{-11}$ split checks the state displacement.

The [3,430 proper placements and 30 fit checks](data/large_windows.csv) include every allowed omitted site at width $N-1$. For $J=0,\eta=0.9$, either model, the smallest proper-window error is about **27.01694%** at all three sizes. This minimum is achieved even when just one inactive spin is omitted, with initial MPO bond two. At zero bias all corresponding optima are below $7\times10^{-16}$. The equality of the two models' width-$N-1$ values at the biased product input is consistent with a local change of basis. The odd pair subspace has equal thermal weights, so a basis rotation restricted to that subspace can turn the parity-exchanging involution into the single-site flip while preserving the incoming pair blocks. This argument is specific to the initial comparison.

## Reproduction

Use the main study environment and retain eight- and ten-spin reference matrices until regeneration finishes. The first command produces large common inputs in the scratch directory. The next two create [reference records](data/large) and the support table. The last two perform standalone checks using small calculations and archived evidence.

```bash
mod=transition_tdvp.complete_layers
python3 -Bm "$mod.large_prep"
python3 -Bm "$mod.large" generate
python3 -Bm "$mod.large_windows" generate
python3 -Bm "$mod.large" check
python3 -Bm "$mod.large_windows" check
```
