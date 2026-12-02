# A scalable projected solver for the odd SWSSB ring

The periodic ring starts in the uniform odd ensemble in the physical $X$ basis. Each site has a unit-rate clock, selecting the original absorption channel with weight $1-\alpha$ and the scrambling channel with weight $\alpha$. The three rates studied are 0.15, 0.44 and 0.80. No-event survival preserves a strictly positive physical population on every initially occupied word at finite time. The two boundary charges of the real, physical-site tensor train enforce odd support at every step. This preparation needs no rank-opening event. [Model and channels](../swssb.py)

## Projected equation and computational cost

Let $D=2^{N-1}$ denote the odd-sector dimension, $x$ the stored root amplitudes and $B$ the isometric gauge-fixed two-site variation frame. The matrix-free equation is

$$
2B^*[(\sqrt D\,x)\odot Bv]=B^*L(\sqrt D\,x^2).
$$

Scaling both sides by $\sqrt D$ keeps the force equation resolvable in an approximately uniform state. The code distributes the scale over the physical sites. At fixed rank its arrays grow with the tensor cores and the number of tangent coordinates. It constructs neither a vector of $D$ amplitudes nor a matrix of tangent coordinates. A dimensionful absolute stopping threshold on the unscaled right side can otherwise accept a zero force as the chain grows.

The generator uses a finite-state MPO for the sum of all interior transitions and three extra terms crossing the periodic cut. The MPO has bond at most 22 for every chain length. The fused implementation forms the temporary scaled square using unordered equal-charge virtual pairs (at most $\sum_q \chi_q(\chi_q+1)/2$ states). It rounds that square to an independent work rank $w$. Left and right environments then contract $B^*L$ directly against the temporary square. These environments have dimensions bounded by a constant times $\chi\cdot22\cdot w$. Eliminating the explicitly multiplied source saves both storage and a source approximation. The square truncation still contributes an allowance $N[1+\alpha+(1-\alpha)\sqrt2]\epsilon_{\rm sq}$ to the scaled projected residual. [Finite-state generator](ring_channel.py) · [Symmetric square and fused projection](ring_fused.py)

Each projected Krylov matvec decodes one variation and contracts it against the stored root and frame. A fixed-budget interval test on the odd sector selects PCG when it proves positive amplitudes. A zero-start, unshifted LSMR solve covers inconclusive stages. Its finite iterations approximate the minimum-norm solution. The projected residual after radial removal and force rounding is recorded. The optional explicit-source control also measures the full physical defect. In fused mode the end-to-end defect check below can cover errors from all stages and the retraction; the unmeasured full instantaneous residual is empty in the journal. Identity and the existing positive product preconditioner are both available. A prior is optional.

For fixed state rank, work rank, Krylov ceiling and certificate degree, the number of contractions in a proposal increases linearly with $N$. Their shapes depend polynomially on the ranks. The tangent dimension is $O(N\chi^2)$. The RK4 retraction sees a bond of at most $\chi+4w$. Strict adaptive acceptance can require more steps, a larger $w$ or a larger $\chi$ as accuracy or $N$ increases. The outward checker also pays for integer bit lengths, which grow with the length of a contraction. The practical and outward cost measurements below include this distinction.

## Signed global error at accepted times

For a proposed step $x\mapsto y$ of width $h$, let $u_k$ approximate $h^kL^k(Sx^2)/k!$, and set $q(s)=\sum_{k=0}^p s^k u_k$, $0\le s\le1$. The numerical path advances only $x$. The local check reconstructs a fresh polynomial from the incoming numerical square and discards it after the proposal. The floating implementation uses $S=\sqrt D$. The outward implementation uses the exactly representable $S=2^{\lfloor(N-1)/2\rfloor}$.

Write $r_0=\|u_0-Sx^2\|_2$, $r_k=\|u_k-hLu_{k-1}/k\|_2$, $r_{p+1}=h\|Lu_p\|_2/(p+1)$, and $d=\|Sy^2-q(1)\|_2$. Variation of constants and stochastic $\ell^1$ contraction give

$$
\|y^2-e^{hL}x^2\|_1
\le (\sqrt D/S)\left[d+\sum_{k=0}^{p+1}r_k\right].
$$

Each coefficient residual is charged once because $\int_0^1ks^{k-1}ds=1$. Taking the square root bounds the local Hellinger error. A second bound controls the scaled $\ell^2$ defect by $d+e^{hN(1-\alpha)(\sqrt2-1)}\sum r_k$. Dividing this by $S[\max(0,\min y)+e^{-Nh/2}\max(0,\min x)]$ gives another Hellinger bound on the odd support whenever the denominator is positive. The factor $e^{-Nh/2}$ follows from no-event survival. The smaller valid local bound is accumulated using contractivity of Hellinger distance. At each accepted endpoint, $2\|y_-\|_2$ bounds the difference between its signed and unsigned roots. The stored endpoint sign is charged once at that endpoint. The controller rejects a proposal when its signed ledger exceeds the allocated error budget $\epsilon t/T$. Rejection leaves the last root, prior and cumulative ledger intact. This ledger certifies the accepted times. [Floating checker](ring_certificate.py) · [Controller](ring.py)

The outward implementation interprets the stored binary64 tensor entries and time differences as exact rationals and the physical rate as its stated decimal. It validates every polynomial coefficient residual through integer contractions of two tensor trains, even when the coefficient proposal was rounded. Fixed-size local blocks provide a rigorous lower bound on odd amplitudes by interval arithmetic. Dyadic square-root enclosures and rational exponential inequalities complete the bound. Only local physical blocks are enumerated. This checker requires no independent reference trajectory and no global list of odd words. It can become expensive or inconclusive. [Outward implementation](ring_rational.py)

For a linear interpolation of two stored roots with accepted endpoint bounds $b_i,b_{i+1}$, a separate bound over the entire segment is $\max(b_i,b_{i+1})+\sqrt{Nh/2}$. No-event survival bounds the motion of the exact physical root over an interval of width $u$ by $\sqrt{Nu}$. Convex interpolation of the two endpoint comparisons and Cauchy–Schwarz yield the stated expression. `continuous=True` additionally enforces this ceiling on every accepted segment. For the recorded 64-site fused outward run the full linear-segment bound is 0.400272011301, whereas the accepted-time bound is 0.000464184003. [All segment enclosures](results/ring_segments.csv)

## Representation cost versus overhead

Each path begins at the physical preparation. Direct independent signed scoring and Schmidt spectra use the translation-lumped Markov reference through 16 sites. For larger systems, a one-site translation $U$ gives the reference-independent lower bound $\|x-Ux\|_2/2$. The emitted floors use the realized root bond at the stated time. TT-SVD gives an attainable approximation at that bond. The maximum discarded norm over physical cuts gives a necessary lower bound.

| Physical comparison | Signed error | Independent spatial comparison |
|---|---:|---|
| $N=8$, $\alpha=0.44$, $\chi=8$, $t=8$, fine mesh | 0.006160 | floor and TT-SVD both 0.006018 |
| $N=12$, $\alpha=0.44$, $\chi=12$, $t=8$, fine mesh | 0.008614 | floor 0.004977, TT-SVD 0.007565 |
| $N=12$, $\alpha=0.15$, $\chi=12$, $t=8$, fine mesh | 0.01795 | floor 0.001798, TT-SVD 0.002776 |
| $N=12$, $\alpha=0.80$, $\chi=12$, $t=8$, fine mesh | 0.005984 | floor 0.003718, TT-SVD 0.005489 |
| $N=16$, $\alpha=0.44$, $\chi=4$, $t=8$, low-work path | 0.22185 | floor 0.09365, TT-SVD 0.1349 |

The 12-site spectrum shows a larger representation cost at the transition reference rate than at either off-critical rate. The largest error in the dynamics occurs at 0.15. These finite cases separate the size of the root from additional solver and trajectory errors. At 32 and 64 sites both low-work paths reached $T=8$ in 8.4 and 17.6 seconds. Translation defects alone imply signed errors of at least 0.0531 and 0.0495, already above $10^{-2}$. Those lower bounds describe the evolved states; they do not bound the best state at the same rank.

An independent large-chain representation check uses the Lipschitz continuity of distance to the set of rank-$k$ matrices across a cut. If the stored outward-certified root has error $e$, its single-cut Schmidt tail minus $e$ lower-bounds the true tail. A separately constructed rank-$k$ TT lies within its measured distance to the stored root plus $e$ of the true root. The verifier contracts the two virtual Gram matrices exactly, certifies lower eigenvalue thresholds by the rational characteristic polynomial and counts its real roots above each candidate threshold. It also checks the sign of the compressed candidate. Floating singular values only select a physical cut and candidate thresholds.

At 64 sites and $t=0.01$, every bond-one approximation has error at least 0.706642597184. One explicit positive odd bond-two root has error at most 0.000471525249. This proves the minimum bond for $10^{-3}$ signed error at that instant is two. The evolution that supplied the certificate used bond four. At six sites and $t=8$, the corresponding rigorous interval for the **optimal bond-four error** is [0.044665421774, 0.044726603552]. These results require no independent enumeration of physical configurations. [Outward representation evidence](results/ring_representation.csv) · [Gram and Schmidt verifier](ring_representation.py)

The source-assembly control used three fresh processes per variant and rotated the measurement order. All variants used the same root at $t=1$, work cap and frame. On 14 sites, $\chi=32$, $w=48$, explicit uncompressed assembly took a median 0.213 CPU seconds and 146.6 MiB peak process RSS. Fusing the projection took 0.0555 CPU seconds and 58.5 MiB. The largest materialized TT bond fell from 1056 to 272, and the two projected right sides agreed to relative $1.06\times10^{-14}$. Adding a separate work-rank cut on the source gave relative bias $5.03\times10^{-5}$. The 12-site explicit and fused results agreed to $7.82\times10^{-15}$, with medians 0.103/0.0274 CPU seconds and 100.1/54.8 MiB. At eight sites all three were small and their wall times varied with machine load. [Repeated measurements](results/ring_frozen.csv) · [Measurement driver](ring_frozen.py)

In the full 12-site paths with the same uncompressed generator action and square work cap, fused and explicit assembly reached $T=8$ with respective every-step peaks 0.000204715 and 0.000204715. Measured wall times were 144 and 244 seconds under concurrent load. These are single end-to-end observations. The repeated frozen measurements isolate the assembly cost. A second, rounded-source 12-site family cleared $10^{-3}$ on both 0.14 and 0.09 meshes, with peaks 0.00023835 and 0.00023983. At 14 sites the fused paths reached time 8 on both 0.22 and 0.14 meshes, with peaks 0.00062152 and 0.00060759 at state/work caps 32/48. The coarser explicitly assembled family agreed with the fused peak within $5\times10^{-14}$. At 16 sites with the same rank caps and 0.22 mesh the fused peak rose to 0.015416. At the endpoint TT-SVD gave 0.001048 and the single-cut floor was 0.000645. The solver used its least-squares fallback on 65 stages, and the explicit trajectory reached peak 0.015435. The observed excess over achievable compression at 16 sites includes dynamical and finite-solve errors.

## Which components are needed

On six sites through $T=8$, $\alpha=0.44$, $h=0.1$ and $\chi=8$, cold and transport-initialized identity solves had observed peaks $4.755\times10^{-6}$ and cumulative binary64 bounds $2.25\times10^{-5}$ or less. The positive product metric gave the same accuracy. Reducing work rank 16 to 8 maintained that result. Two Krylov iterations raised the peak to $4.57\times10^{-4}$ and the bound to 0.00614. Midpoint on the same mesh gave peak $9.28\times10^{-4}$ and bound 0.00430. Cutting the state to four raised the peak to 0.0531. At eight sites, $\chi=8$, the product metric reduced matvecs from 1035 to 476 on a separate $T=2$ run while the signed peak stayed near 0.01019. Iteration counts alone would miss the spatial failure.

The lean fused, cold, identity-metric six-site $T=8$ outward trials on independent 0.12 and 0.08 meshes gave every-step upper bounds $8.95\times10^{-5}$ and $2.51\times10^{-5}$ with observed peaks $6.09\times10^{-6}$ and $1.76\times10^{-6}$ at state/work caps 8/8. The 64-site fused run with $\chi=4$, $w=8$ used the outward controller from zero through 0.01 and gave bound 0.000464184003. Its unfused equivalent gave 0.000463318323. The exact outward checks took 79.1 s and 62.8 s respectively on the shared host. In a binary64 check through 0.02, the strict 64-site RK4 run gave $1.385\times10^{-4}$. A fixed-work midpoint run through that time at 96 sites gave $2.936\times10^{-4}$. The certificates differ in arithmetic, mesh and polynomial degree. These early bounds and the late translation lower bounds specify the current validated scope.

A minimal controlled configuration here uses physical charge constraints, a resolved projected solve, sufficient state/work ranks, normalization and retraction, and an endpoint sign and local-channel ledger. Fixed-budget sign checks plus a zero-start least-squares fallback keep the per-stage cost bounded even when positivity cannot be proved. This ring needs no persistent factor witness. Warm starts and the product inverse metric are optional acceleration choices on the tested configurations. The most accurate economical setting depends on the time/rank scale; a certificate can expose a failure without identifying its cause.

## Reproduction

From the repository root, use one BLAS thread per process. `ring.evolve(config, checkpoints)` yields the physical clock, tensor root and proposal record, including rejections. `ring.step(x, prior, h, config)` provides a single proposal for an external controller. The default is fused assembly. Set `fused=False, direct=True` for explicit uncompressed assembly and `fused=False, direct=False` for the separately rounded source control. The generator draws its local rates and event tables from the repository physics model. For a conservative integer audit select `arithmetic="outward"` and a positive target. `certificate_order=0, target=0` selects an observed practical run.

~~~sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
p=transition_tdvp.scalable_siip
python3 -m "$p.ring_study" --jobs 2
python3 -m "$p.ring_frozen"
python3 -m "$p.ring_verify"
python3 -m "$p.ring_representation"
python3 -m pytest -q transition_tdvp/scalable_siip/ring_test.py
~~~

The complete audit reconciles 83 connected trajectories, 4,039 accepted steps and 15,656 physical force stages. It independently rescores 72 saved terminal roots through 16 sites, verifies the translation bound on all saved endpoints, and checks 406 outward initial/accepted endpoint records. All 12 ring tests passed. The study driver can take case-name prefixes. It reuses completed journal files. Each case records the force-stage data, signed scores or intervals, and saved terminal tensor. [Study driver](ring_study.py) · [Trajectory table](results/ring_summary.csv) · [Archive verifier](ring_verify.py) · [Verification receipt](results/ring_verification.json)
