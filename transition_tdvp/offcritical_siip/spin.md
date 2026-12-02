# S120 with independent onsite dephasing

Adding jumps $\sqrt\gamma\,X_j$ with $\gamma=1$ makes the ten-site canonical root easier to evolve. At state/work bonds 6/12, the peak signed error through $T=8$ fell from 0.00922 for the original interval to 0.00158 on the same mesh. The error still increased with chain length. On a fixed low-cost configuration the 64-site perturbed chain reached $T=8$, with global signed error at least 0.1928 during the transient and below $4.1\times10^{-15}$ at the end. [Matched trajectories](results/spin/summary.csv) · [Signed checks and spatial costs](results/spin/checkpoints.csv)

## Physical deformation

The original $N-1$ jumps $X_j+X_{j+1}$ and both unit-strength endpoint jumps remain in the generator; the initial state is the $Z$-polarized product. Independent onsite dephasing has rate $\gamma$ in this convention. In the common jump eigenbasis let $d_j=s_j-s'_j$ for $s_j,s'_j=\pm1$. A time interval $h$ multiplies each operator element by
$$
\exp\!\left[-\frac{h}{2}\left(d_1^2+d_N^2+\sum_{j=1}^{N-1}(d_j+d_{j+1})^2+\gamma\sum_j d_j^2\right)\right].
$$
This factor supplies the short channel and integrating factor. Its derivative supplies the Galerkin source and the linear part subtracted at each stage. The separate opening uses positive window factors of the modified short channel and the modified physical one-flip block. Independent tests compare the MPO generator and finite channel against explicit Lindblad jump eigenvalues at three values of $\gamma$. The zero-rate solver reproduces the predecessor on a common opened root and smooth step. [Physical implementation](spin.py) · [Regression tests](spin_test.py) · [Original model, supplementary section X](https://arxiv.org/html/2610.18983v1#A10)

The first-order one-flip jump Gram matrix has diagonal $2+\gamma$ and unit nearest-neighbor entries. Its least eigenvalue is $\gamma+2-2\cos(\pi/(N+1))$, uniformly above $\gamma$ for finite $N$. By contrast the smallest nonzero density-coherence decay rate is $4+2\gamma$ even in a finite interval. Each nonempty connected mismatch run costs at least four in the undeformed generator because it has two ends. The onsite penalty adds at least $2\gamma$, and a single mismatch attains the sum. Diagonal matrices remain stationary. The one-flip spectral edge controls the original short-time CMI calculation. The paper leaves the fixed-positive-time asymptotic CMI of the original S120 open. A positive one-flip gap alone supplies no theorem for the perturbed model's finite-time Markov length.

The *full* root Sylvester equation can still be ill-conditioned. The commuting channel is an average over jointly Gaussian onsite rotations with tridiagonal covariance. The rotations on alternate sites are independent. Tracing out the rest therefore leaves $m=\lceil N/2\rceil$ copies of the one-site state with eigenvalues $p_\pm=(1\pm e^{-(4+2\gamma)t})/2$. The eigenvalue ratio of a partial trace is bounded above by that of the full positive density. Hence
$$
\kappa(\sqrt{\rho_N(t)})=\kappa(\mathcal S_{\sqrt{\rho_N(t)}})\ \ge\ (p_+/p_-)^{m/2}.
$$
At $N=64,\gamma=1$ this exceeds $10^{16.46}$ at $t=1/32$ and $10^{7.13}$ at $t=1/8$. Restricted tangent equations can avoid some poorly conditioned directions, and small eigenvalues carry little Frobenius weight. The bound explains why removing the one-flip soft mode cannot by itself establish well-conditioned global integration. [Condition estimates](results/spin/sylvester_condition.csv)

## Connected physical trajectories

S-II-P forms the source from $X^2$ at each stage, first projects it onto the two-site physical frame, solves the projected Sylvester equation by damped Arnoldi, removes the radial component, and retracts the numerical root at fixed rank. The algorithm advances only $X$. The same counter metric and integration settings are used within each matched family. The physical preparation, gamma-dependent opening, early transient, and final state are all included. Time budgets apply to evolution. Scoring is charged separately. The timings are single trials on a shared host. [Driver and numerical configurations](spin_study.py)

| $N$ | $\gamma=0$, mesh 1.45 | $\gamma=1$, mesh 1.45 | $\gamma=1$, mesh 0.85 |
|---:|---:|---:|---:|
| 4 | 0.001051 | 0.000466 | 0.000435 |
| 6 | 0.003699 | 0.000847 | 0.000631 |
| 8 | 0.007011 | 0.001260 | 0.000898 |
| 10 | 0.009215 | 0.001579 | 0.001131 |

Each entry is the maximum global signed Frobenius distance at **every stored endpoint** from zero through 8, using bond/work 6/12, up to 40 Arnoldi directions, Lawson midpoint, and opening window three. Offline reference scores use an independent Kraus-factor SVD through eight sites and the two complement symmetry eigensolves at ten. The measured ten-site times on mesh 1.45 were 64.0 and 64.9 s for $\gamma=0,1$ respectively. The 10-site, six-bond tangent dimension peaked at 2,784, compared with $4^{10}=1,048,576$ full physical coordinates.

Increasing the bonds to 8/16, the opening window to four, and using Lawson fourth order with up to 52 directions gave perturbed signed peaks $3.33\times10^{-5}$, $6.87\times10^{-5}$, and $9.27\times10^{-5}$ at 4, 6 and 8 sites on mesh 1.0. The eight-site repeat on mesh 0.7 gave $9.28\times10^{-5}$. The two eight-site peaks were at times 0.07772 and 0.06159. Two ten-site bond-eight midpoint trials exhausted the existing tensor-product budget in optional diagonal balancing at their first smooth step. Their raw records contain only the accepted opening. [All cases and statuses](results/spin/summary.csv)

At ten sites, $\gamma=1$, $t=1/8$ and realized bond six, the best single-cut Schmidt floor was 0.0001091 and TT-SVD attained 0.0002727. The mesh-1.45 evolved root had error 0.001205, so at least 0.000932 exceeds the optimal unconstrained spatial cost at that time. This excess includes the restricted force, time discretization, support treatment and previous cuts. [Matched rank comparisons](results/spin/checkpoints.csv)

The cheaper scan fixed bond/work at 4/8, 12 directions, first-order Lawson integration, and the current-root excitation predictor in the earliest interval. With $\gamma=1$ the observed maxima at 4, 6, 8 sites were 0.00764, 0.00737, 0.01172. At 16, 32 and 64 sites, independent lower bounds already reached 0.02513, 2.0000 and 0.19287. The corresponding execution times to $T=8$ were 10.7, 23.2 and 138.3 s. At 64 sites the largest variation frame had 11,776 coordinates. The $\gamma=0$ 64-site trajectory exhausted its evolution budget at 3.095 with peak error at least 1.9878. These finite sizes demonstrate fixed-budget execution and failure at a uniform $10^{-2}$ path tolerance.

The 32-site perturbed calculation converged to the negative identity root at $T=8$ to numerical precision. A matched ablation reversed a global sign when the trace of the proposed Hermitian root was negative, which occurred once at $t=0.00600625$. It reached the correct late stationary sign within $2\times10^{-15}$ but still had transient error at least 1.4492. A sign test alone cannot repair trajectory error across mixed-sign directions. [Replayable 32-site roots, including the wrong-sign endpoint](results/spin/fixed_n32_g1.npz)

## Bounds and acceptance

The verifier computes the exact finite-time physical density MPO from the specified preparation. Its bond is independent of $N$. This check acts only on a proposed stored root. On a bounded low-excitation subspace $P$, the omitted probability $m$ is measured by a counting MPO. Replacing the positive root by $\sqrt{P\rho P}$ costs at most $\sqrt{2m}$ in Frobenius norm. Counting the portion of the numerical root outside $PXP$ retains its sign in the comparison. A second bound uses the exact finite-time density's distance to the uniform density via its off-diagonal MPO and the distance of the signed numerical root to $I/\sqrt{2^N}$. A separate lower bound follows from contractivity of positive-root distance under a partial trace on up to four sites, with the skew-Hermitian part charged for a general numerical root. The inequalities are exact-arithmetic results evaluated in binary64. [Scoring and enclosures](spin_score.py)

The online gate accepts the opening or a smooth proposal only if its signed upper bound meets the target. Rejections retain the last accepted root, time and predictor and retry a shorter step. At 8 sites, $\gamma=1$ and bond/work 6/12, **both** meshes reached $T=8$ under the $10^{-3}$ gate. Mesh 0.85 gave maximum bound 0.00089812 over 57 accepted updates, without a rejection. Mesh 1.45 gave 0.00098260 over 41 accepted updates following two rejections. The latter would have exceeded tolerance on its ungated mesh. These small-chain checks can select the entire subspace of dimension 256. [Controller](spin_guard.py) · [Gate records](results/spin/guards.csv)

At fixed bond/work 5/10, a six-direction first-order solve and sector budget 80, the $\gamma=1$ trajectories at 16, 32 and 64 sites all passed $10^{-2}$ through the common time $2^{-15}$, with respective bounds 0.00235, 0.00473 and 0.00948. At $10^{-3}$ the 16- and 32-site runs reached $2^{-18}$. The 64-site gate stopped at $2.86\times10^{-6}$ on that request and passed the shorter $2^{-19}$ horizon with bound 0.000706. It used only 65 states out of $2^{64}$ in the largest selected block. Larger-time, high-accuracy large-chain scaling remains open. A wide upper bound at early times records unresolved accuracy; the reduced-state and stationary lower bounds separately identify actual failures.

## Reproduction

From the repository root, set one BLAS thread per process. The streaming integrator also accepts custom rates via `spin.Config(gamma=...)`. The complete numerical settings are in each journal. The published run lists can be read directly from the two CSV tables.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
m=transition_tdvp.offcritical_siip
python3 -m "$m.spin_study" resolved_n10_g0_m1.45 resolved_n10_g1_m1.45 --aggregate
python3 -m "$m.spin_guard" long8_m1.45 long8_m0.85 short64 s64_g1_e0.01
python3 -m "$m.spin_verify" --replay fixed_n4_g0 fixed_n4_g1 fixed_n32_g1
python3 -m pytest -q transition_tdvp/offcritical_siip/spin_test.py
~~~

[Model verification and snapshot checks](results/spin/verification.json)
