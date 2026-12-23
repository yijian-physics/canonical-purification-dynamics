# Local unitary evolution of the fermion pump

With unit onsite gain, **the same range-six circuit met the 1% global signed-root target on 32, 64, 128 and 256 sites through time 8**. Without onsite gain, it missed at every size. A separate circuit built from individual local gain channels showed the same pattern. A 64-site matrix product state (MPS) replay confirmed the difference after compression and conversion back to the ordinary physical and reference basis.

![Rotation range, system size and preparation width with and without onsite gain](results/local_pump/pump.png)

The [original Procrustes experiments](pump.md) fitted the square roots of reduced density matrices. Here we exploit the Gaussian structure of this vacuum pump. The first two methods propagate the previous state at each step. Their gates are local in **doubled fermionic modes**. The last experiment uses **ordinary paired sites** and independently prepares each requested time. All three use the same observable. [134 runs](results/local_pump/summary.csv) · [Every endpoint](results/local_pump/trajectory.csv) · [Reproduction commands](reproduce.md#local-gaussian-pump)

## Matched trajectories

The open chain starts in vacuum. Bond jumps are $c_j^\dagger+c_{j+1}^\dagger$ and the optional onsite jumps are $\sqrt{\gamma}\,c_j^\dagger$. Each entry is the largest observed $\|X(t)-\sqrt{\rho(t)}\|_F$ at time zero and all 37 completed intervals, including the first step to $10^{-4}$. The maximum time step is 0.25. Each pair of columns keeps the numerical controls fixed as the onsite rate changes. Neither the phase nor the signs of the amplitude are adjusted.

| Sites | Range 6, $\gamma=0$ | Range 6, $\gamma=1$ | Channel width 16, $\gamma=0$ | Channel width 16, $\gamma=1$ |
|---:|---:|---:|---:|---:|
| 32 | 0.36102 | **0.001546** | 0.18872 | **0.002248** |
| 64 | 0.45451 | **0.002260** | 0.29925 | **0.003878** |
| 128 | 0.59620 | **0.003247** | 0.43936 | **0.006055** |
| 256 | 0.78780 | **0.004627** | 0.61938 | **0.008940** |

Range six means the two modes in a rotation are at most six lattice spacings apart. The channel width counts all physical sites in a block. At 256 sites and unit gain the range-six trajectory applied 233,692 rotations in 0.128 CPU seconds, while the width-16 trajectory applied 37,777 block rotations in 6.81 CPU seconds. These are single measurements of the dense Gaussian implementation with scoring excluded. The two gate counts measure different operations. At 256 sites, range five missed with 0.010843 at unit gain. Range eight with two symmetric subdivisions reached **0.000843**. Its zero-gain control reached 0.54783. The peak matters even for a relaxing system. At 64 sites and unit gain, range four ended at 0.006855 but reached 0.014821 at time 4.25.

## Why a local rotation works

Write $K$ for the gain Gram matrix. It has off-diagonals $+1$ and the diagonal is the open-chain degree plus $\gamma$. From vacuum the hole covariance is $Q(t)=e^{-tK}$. In an oriented Slater representation the positive root has occupied columns
$$
F(t)=\begin{pmatrix}\sqrt{I-Q(t)}\\ \sqrt{Q(t)}\end{pmatrix},
\qquad F(0)=\begin{pmatrix}0\\I\end{pmatrix}.
$$
The upper rows are physical particles and the lower rows are reference holes. The mode angle is
$$
\theta_t(x)=\operatorname{atan2}\left(\sqrt{-\operatorname{expm1}(-tx)}, e^{-tx/2}\right).
$$
Thus $F(t)=(\sin\theta_t(K),\cos\theta_t(K))^\top$ in block notation. All functions of the same $K$ commute. The exact frame transport from $t_0$ to $t_1$ is
$$
\exp\begin{pmatrix}0&D\\-D&0\end{pmatrix},
\qquad D=\theta_{t_1}(K)-\theta_{t_0}(K).
$$
Taking finite differences of the angles handles the square-root opening at the vacuum. The [time integrator](pump_gaussian.py) computes a row of $D$ from the principal submatrix within $r+2$ sites of its center. Only the true chain ends receive the endpoint diagonal. It averages the estimates from both ends of each pair and drops distances greater than $r$. At $r=6$, each eigensolve covers at most 17 sites and the union of two stencils spans at most 23. The program groups pairs by signed displacement. A symmetric forward and reverse product of Givens rotations implements the increment, with an optional subdivision into equal angle increments.

**The range dependence has a direct explanation for this pump.** In the bulk $K(k)=\gamma+2+2\cos k$. For $\gamma>0$ its real part stays positive in the strip $|\operatorname{Im}k|<\operatorname{arcosh}(1+\gamma/2)$. There $\arccos(e^{-tK(k)/2})$ is analytic for $t>0$, giving exponential Fourier decay on any smaller strip. For $\gamma=0$ the angle has a $\sqrt t\,|k-\pi|$ cusp at the dark mode, giving an algebraic tail of order $d^{-2}$ at distance $d$. This argument concerns the exact bulk kernel. The finite calculations additionally include stencil, splitting and possibly compression errors.

This agrees with the [physical CMI analysis](../offcritical_siip/physics.md#finite-time-bulk-cmi) and the [original infinite-chain result](https://arxiv.org/html/2610.18983v1#A2). Screening has a scale. On 64 sites at range five, increasing $\gamma$ through 0, 0.05, 0.25, 0.5, 1 and 2 gave peaks 0.5830, 0.2359, 0.0713, 0.0248, 0.00528 and 0.000937. Finite Markov length alone supplies no fixed radius for a prescribed global tolerance. These experiments give no complexity lower bound for other lifts or for direct Gaussian simulation.

## Lifting the actual split channels

The [channel circuit](pump_channels.py) uses the same individual site and bond exposures as the original symmetric [physical schedule](pump.py). A window of $W$ sites has its own vacuum-initialized hole covariance on at most $W+4$ sites. The cache includes all jumps contained inside its two-site padding on each side and omits jumps across its open edges. For each jump, restrict the cache to the active window before and after the exposure. With $C=\sqrt Q$ and $S=\sqrt{I-Q}$, apply
$$
U(Q_{\rm after})U(Q_{\rm before})^\top,\qquad
U(Q)=\begin{pmatrix}C&S\\-S&C\end{pmatrix}.
$$
This fixes the action on the orthogonal complement as well as the occupied columns. It uses only cached local physical information and acts on the current frame. The cost of the local eigensolves is polynomial in $W$. The full-width control reproduces the positive root of the split density in [small-chain tests](pump_gaussian_test.py).

We checked three explanations for the earlier misses.

- **Order.** Uniform onsite gain rescales the hole covariance by a scalar after a full layer. The split physical endpoints agree in either order. In the original 8-site unit-gain 4/6 Procrustes run at cap 16, moving the onsite layer first reduced the [bond-first peak](results/pump_order_n8g1_cache46_bonds-first.json) from 0.09714 to [0.09339](results/pump_order_n8g1_cache46_sites-first.json). Both missed. The new 64-site width-16 channel lift passed in both orders at 0.00443 and 0.00388.
- **Window.** At 64 sites, unit gain and onsite-first order, widths 8, 12, 14, 16 and 18 gave 0.22885, 0.02927, 0.01049, 0.00388 and 0.00322. A narrow window can still fail. Several controls changed together relative to the earlier Procrustes benchmarks.
- **Step size.** At width 16, halving the physical step changed the 64-site channel peak from 0.00388 to 0.00390 with gain and 0.29925 to 0.29957 without gain. For the angle method at range eight, one, two and four subdivisions reduced the gain peak from 0.001503 to 0.000414 and 0.000242. The original pump stayed near 0.316.

## Independent tensor replay and sign checks

The [Gaussian observer](pump_benchmark.py) constructs a full-chain reference $Y$ in the existing [staggered cosine basis](../coherent_long_time/pump.py) only after the step. For oriented orthonormal frames the signed distance squared is $2-2\det(Y^\top F)$. Near positive unit overlap we evaluate the principal-angle losses from $(I-YY^\top)F$ to avoid cancellation. The largest measured $\|F^\top F-I\|_F$ in the 134 runs was below $5.3\times10^{-12}$. [Fock expansion tests](pump_fock_test.py) compare determinants to dense roots, including a sign reversal. Disabling the observer reproduces the same evolved frame.

The [MPS replay](pump_mps.py) uses the same angle layers with no Slater frame. It moves a fermion mode with signed swaps, applies the rotation, restores site order and truncates the spatial cuts by SVD. The ordinary matrix basis needs the Jordan–Wigner signs. For occupation bits $a_j,b_j$ the interleaved site stores $(a_j,1-b_j)$. Conversion multiplies by
$$
(-1)^{\sum_j(a_j+b_j)\sum_{\ell<j}(1-b_\ell)}.
$$
One parity bit suffices, so the readout bond may double. Dropping this sign would change the global amplitude. An independent [Schmidt observer](../pump_scaling/representation.py) brackets the signed distance using the reference truncation radius. The intervals are numerical and exclude floating-point error.

| 64 sites, range 5 | Internal cap | Peak signed distance interval | Evolution CPU seconds |
|---|---:|---:|---:|
| [Original](results/local_pump/mps_n64_g0_c20.json) | 20 | 0.55943–0.59029 | 80.15 |
| [Onsite gain](results/local_pump/mps_n64_g1_c20.json) | 20 | **0.005246–0.005305** | 73.91 |
| [Onsite gain](results/local_pump/mps_n64_g1_c24.json) | 24 | **0.005248–0.005307** | 104.04 |

Each replay applies 47,508 rotations, normalizing once per interval. At unit gain the untruncated Gaussian peak was 0.005282. The internal state costs $O(N\chi^2)$ storage and the MPS replay costs $O(Nr^2\chi^3)$ work per subdivision at fixed local dimension, plus local angle construction. The dense Gaussian simulator stores $2N^2$ entries and applies $O(Nr)$ rotations to rows of length $N$ per subdivision. Only the MPS implementation has linear state storage at fixed cap. CPU observations exclude basis conversion and independent scoring. They are individual measurements on a shared Apple Silicon host, with a single BLAS thread requested.

## Strictly local paired-site preparation

The [right-to-left sweep](pump_sweep.py) answers a separate question. At a requested time $t$, let $U_k$ be the above Gaussian rotation for an isolated open $k$-site chain. From vacuum, add one site on the left at a time, using $k=\min(W,\text{current length})$. Apply $U_k$ times the inverse of $U_{k-1}$ embedded on the rightmost $k-1$ sites, taking the empty inverse as identity. The full-width construction telescopes. At finite width the gate at the largest size is reused as the window slides.

Every site to the left is still vacuum when its gate starts, so the omitted exterior parity strings act as identity. [Dense paired-spin tests](pump_sweep_test.py) verify this directly. This circuit has sequential depth $N$ and starts afresh at each observation. Its widths do not describe a connected time trajectory.

| Sites | First width at 1%, original / gain | First width at 0.1%, original / gain |
|---:|---:|---:|
| 32 | 29 / 6 | 32 / 9 |
| 64 | 55 / 7 | 63 / 9 |
| 128 | 97 / 7 | 124 / 9 |
| 256 | 159 / 7 | 241 / 10 |

The [width search](results/local_pump/widths.csv) tests all smaller integer widths in order and stops a failed width at the first observed violation. Every passing width was checked at all 38 clocks. These are minima for this particular sweep and time grid. Bounds between clocks, general interacting models and asymptotic scaling at fixed global error remain open.
