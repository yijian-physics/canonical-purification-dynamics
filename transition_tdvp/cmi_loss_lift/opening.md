# Polarized S120 at the start of the evolution

The open spin chain has jumps $`X_j+X_{j+1}`$ and a single $`X`$ on each endpoint. The initial state is a product of $`Z`$-polarized spins. There is **no added onsite dephasing**. The original [S120 analysis](https://arxiv.org/html/2610.18983v1#A10) identifies the singular initial response. We compare *information loss* and *incoming information* along the same opening, then test lifts at strictly positive times.

## A moving interval with small loss

Supply the exact canonical root at $`t`$ and double the exposure of each jump, first the nine bonds in spatial order and then the two endpoints. The physical channels commute, so this sweep gives the exact state at $`2t`$. A gate on $`W`$ sites uses a regularized [Procrustes fit](../local_lift_comparison/spin.md) from the scheduled physical marginal on $`R=W+2`$ sites. The unitary is applied to the running doubled state. We use the full spin Hilbert space with no spatial compression for this comparison.

| $`N=10`$, interval | $`W`$ | Peak incoming CMI | Peak loss | Root motion | Peak signed error |
|---|---:|---:|---:|---:|---:|
| $`0.01\to0.02`$ | 4 | 0.004055 | 0.0004143 | 0.17862 | 0.007737 |
| $`0.01\to0.02`$ | 6 | 0.001373 | 0.0001313 | 0.17862 | 0.002459 |
| $`0.125\to0.25`$ | 4 | 0.03064 | 0.007854 | 0.41933 | 0.04487 |
| $`0.125\to0.25`$ | 6 | 0.009930 | 0.002518 | 0.41933 | 0.01163 |

Maxima over the 11 exact prefixes may occur on different gates. In the first interval at $`W=6`$ the sum of the measured one-step defects on exact inputs is 0.004185. At the same starting time, an isolated central bond of exposure 0.01 moves the root by 0.05133, loses $`7.04\times10^{-5}`$ of $`7.65\times10^{-4}`$ nats, and has fitted error 0.000402. These are small-system results with a substantial fitting fraction. At the original fixed exposure 0.125 the [bulk tests](s120.md) have appreciable fractional losses.

## What diverges in the original preparation

For fixed $`t>0`$ there is an exponential screening estimate. Each jump averages a product of $`X`$ rotations with a shared random phase. For a bond the phase variable only has to reproduce two harmonics $`a=e^{-2t}`$ and $`a^4`$. One can take phases $`0,\pm\theta`$ in the first harmonic with $`\cos\theta=(1+a+a^2+a^3)/2-1`$ and total probability $`(1-a)/(1-\cos\theta)`$ on the nonzero pair, equally divided. Use independent variables for the jumps.

Condition on both crossing phases of two neighboring spins and average the internal bond. In the common $`X`$ basis the pair density is $`V G V^\dagger/4`$, where $`G_{mn}=a^{(m-n)^2}`$, $`m,n=0,1,2`$. Column $`m`$ of $`V`$ contains the unit phases from the two crossing rotations on words with $`m`$ minus signs, and zeros elsewhere. Taking the Schur complement of the middle entry gives

$$
G\succeq (1-a^2)^2\mathrm{diag}(1,0,1).
$$

The two extreme words each span a single basis state. Thus the output contains a fixed mixture on those words with weight $`p=(1-e^{-4t})^2/2`$, independent of incoming and outgoing phases. In a left-to-right construction, the incoming boundary phase is the only memory passed into the next pair. The outgoing phase is freshly drawn. On this replacement branch the pair and outgoing memory are independent of the past. Flagging the branch can only increase the CMI with the past. The flag is independent and data processing bounds the remaining branch by the incoming memory CMI. The chain rule then bounds the memory CMI after conditioning on the emitted pair by $`1-p`$ times its previous value. On a one-sided buffer of $`b`$ spins this gives

$$
I(A:E\mid B)\le\log(3)(1-p)^{\lfloor b/2\rfloor}.
$$

For a central interval one can grow both sides together with initial entropy at most $`2\log 3`$ and simultaneous reset probability $`p^2`$ per shell of two spins on each side. The constants deteriorate as $`t\downarrow0`$. The same argument applies to a sweep starting at $`t`$ with all accumulated exposures at least $`t`$.

The singular regime is the **lack of a uniform finite length down to zero time**. At exactly zero the state is a product. The following calculation distinguishes the limit from a fixed-positive-time divergence.

## First-order comparison on the original chain

Start at $`t`$, add exposure $`h=t`$ on the two middle spins, and use $`b`$ spins per side. The extra exposure doubles the selected clock. Let $`K`$ have diagonal 2 and nearest-neighbor entries 1. On the subspace of single flips of the polarized vacuum, the density has leading block $`tK`$ and the change replaces $`K`$ by $`K+vv^\top`$, where $`v=e_j+e_{j+1}`$. Restrictions have the corresponding principal submatrices. This follows by applying the jumps once to the vacuum. The anticommutator contributes vacuum terms and off-diagonal vacuum coherences, which do not change the small eigenvalues at first order.

For a region with leading block $`D`$ the entropy at fixed size is $`t(1-\log t)\mathrm{tr}D-t\mathrm{tr}(D\log D)+o(t)`$. Write $`F_m=\mathrm{tr}(K_m\log K_m)`$ for an interval of length $`m`$ and $`G_m`$ for its increase on adding $`vv^\top`$ at its center. With $`N=6b+2`$, $`w=2b+2`$ and $`j=N/2-1`$ the traces cancel to give

$$
i_b=\lim_{t\downarrow0} I/t=F_N-2F_j-F_w+2F_b,\qquad
l_b=\lim_{t\downarrow0}\Delta I/t=G_w-G_N .
$$

The nonaffine part of $`F_m`$ is $`2(m+1)\sum_{k\ge1}2/[d(d^2-1)]`$ with $`d=2k(m+1)`$, by the [interval Fourier expansion](../offcritical_siip/physics.md). Its leading term is $`\zeta(3)/[2(m+1)^2]`$. Hence $`i_b\sim 7\zeta(3)/(9b^2)`$. This also rules out a uniform exponential bound with polynomial size prefactor down to zero. For example, take $`t=b^{-8}`$. The density remainder after the linear term is $`O(N^2t^2)`$ in trace norm by the bounded local generators. Rotating away the first-order vacuum coherences costs another $`O(N^2t^2)`$ remainder since the off-diagonal generator has norm $`O(N)`$. Entropy continuity then costs $`O(N^2t^2(N+|\log t|))`$, negligible relative to $`t/b^2`$ on this sequence.

For the loss, stagger signs to make the tridiagonal off-diagonal entries negative and fold about the bond. Only the odd sector contributes. Its first diagonal is 3, its far end is Dirichlet, and the bond vector is $`\sqrt2`$ times the first basis vector. For a half-interval of length $`m`$ the first diagonal of its inverse after adding $`s=2\cosh u-2`$ is

$$
g_m(s)=\frac{\sinh(u/2)\sinh(mu)}{\sinh u\,\sinh((m+1/2)u)}
=\tfrac12[1-\tanh(u/2)\coth((m+1/2)u)] .
$$

This follows by solving the three-term recurrence from the pinned far end. Integrating the derivative of $`\mathrm{tr}(D\log D)`$ along the rank-one perturbation and using the resolvent formula for the log gives

$$
l_b=\int_0^\infty\log\frac{1+2g_{N/2}(s)}{1+2g_{b+1}(s)}\,ds
\sim\frac{1}{2b^3}\int_0^\infty x^2(\coth x-\coth 3x)\,dx
=\frac{\zeta(3)(1-3^{-3})}{4b^3}.
$$

Here $`x=bu`$. After rescaling, the difference of the two coth terms is bounded by $`2/(e^{2x}-1)`$ and the denominators are at least one, giving an integrable majorant for $`b\ge2`$. Thus the **fraction** lost at first order falls as $`13/(42b)`$. The limits are ordered, first small time and then large buffer. This power is specific to this geometry and relative exposure.

## An explicit lift at leading order

The signed canonical root changes in the single-flip block by $`\sqrt t\,D`$ with $`D=\sqrt{K+vv^\top}-\sqrt K`$. Compute $`D_W`$ from the window matrices alone. Rotate the doubled local vacuum toward the vectorized single-flip block $`D_W/\|D_W\|_F`$ by angle $`\sqrt t\|D_W\|_F`$. The leading relative defect is $`\|D-\mathrm{embed}(D_W)\|_F/\|D\|_F`$. This can be evaluated at large size using only tridiagonal eigenproblems.

| $`b`$ | $`N`$ | $`i_b`$ | $`l_b`$ | $`l_b/i_b`$ | Relative defect |
|---:|---:|---:|---:|---:|---:|
| 4 | 26 | 0.03723 | 0.001828 | 4.91% | 0.885% |
| 16 | 98 | 0.003232 | 5.49e-5 | 1.70% | 0.0827% |
| 64 | 386 | 0.0002212 | 1.03e-6 | 0.467% | 0.00579% |
| 128 | 770 | 5.62e-5 | 1.34e-7 | 0.238% | 0.00148% |

These rows describe coefficients in the limit $`t\downarrow0`$. The leading rotation misses higher orders. For the $`0.01\to0.02`$ full spin sweep at width 6 it gives error 0.0980, while the actual regional fit gives 0.00246. The latter uses extra information from the fit collar. Both methods have the same active width.

Run `python3 -m transition_tdvp.cmi_loss_lift.opening` from the repository root. [Implementation](opening.py) · [Tangent coefficients](results/opening_tangent.csv) · [Isolated gates](results/opening_bond.csv) · [Connected sweeps](results/opening_sweep.csv) · [All measured prefixes](results/opening_gates.csv) · [Tests](opening_test.py).
