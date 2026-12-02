# Optimized S-PCG and S-II-P on three canonical-purification trajectories

Both algorithms evolved the periodic odd SWSSB ring and the two coherent chains from their specified initial states. **Projection order mattered most on restricted physical-site frames.** At eight ring sites and bond four, the two independently resolved velocities on the same positive root differed by 27%. At six S120 sites, resolving the early force and giving it enough working rank brought both methods within 1.8% of the best possible single-cut error at $t=1/8$. At six pump sites both reached the diffusion time $T=36$ on two distinct meshes, with signed error below $8.26\times10^{-5}$ at every accepted step. The same tolerance remains beyond the tested large-chain trajectories.

| Model and physical horizon | S-PCG | S-II-P | What the comparison establishes |
|---|---:|---:|---|
| Ring, $N=10,\alpha=0.44,T=8$, state/work 32/32 | $2.99\times10^{-6}$ | $2.98\times10^{-6}$ | Every-step peak at step 0.075. The coarser 0.15 run also clears $10^{-4}$. |
| Ring, $N=14,\alpha=0.44,T=8$, state/work 32/48 | $6.16\times10^{-4}$ | $6.20\times10^{-4}$ | Every-step peak at step 0.14. Both methods also clear $10^{-3}$ at step 0.22. |
| Pump, $N=6,T=36$, state/work 36/64 | $7.63\times10^{-5}$ | $7.63\times10^{-5}$ | Every-step peak at mesh 0.065. Changing only the mesh to 0.045 gave $8.25\times10^{-5}$ in both arms. This validates the threshold on both grids. The peak increased slightly under refinement. |
| Pump, $N=16,T=256$, state/work 3/4 | 1.099 | 1.072 | Sampled peaks. Computationally stable completion still missed $10^{-2}$ by two orders of magnitude. |
| S120, $N=6,T=32$, state/work 16/64 | $4.37\times10^{-5}$ | $4.37\times10^{-5}$ | Every-step peak on the coarser of two meshes. |
| S120, $N=6,T=32$, state/work 64/64 | $2.56\times10^{-6}$ | $2.56\times10^{-6}$ | Every-step peak on both meshes. |

Each error is $\|X_{\rm stored}-\sqrt{\rho_{\rm phys}}\|_F$, with sign retained. A work cap can saturate the finite physical chart and make its ambient arithmetic exponential in $N$. Some high-accuracy coherent results use that optimization. In a departure from the original generic protocol, explicitly labeled finite-size trials also use the current numerical root spectrum to gate the solve. The independent physical reference remains offline. Separate restricted-chart and finite-work experiments exercise the two distinct variational equations. [All target classifications](results/classifications.csv) · [Two-mesh validations](results/mesh_validation.csv) · [Finite-chain scope and budgets](performance.md)

The time curves join scored endpoints. Zero errors are drawn at $10^{-16}$ on the logarithmic scale.

![Connected signed errors from the preparation through early and late times](figures/trajectories.png)

## Physical equations and algorithms

The ring uses a unit Poisson clock per site, absorption weight $1-\alpha$, scrambling weight $\alpha$, and the uniform odd ensemble. The three principal rates are 0.15, 0.44 and 0.80. The open pump uses the $N-1$ unit-rate jumps $c_j^\dagger+c_{j+1}^\dagger$ on the vacuum. The S120 interval uses $\sigma_j^x+\sigma_{j+1}^x$ on each interior bond and the two end jumps $\sigma_1^x,\sigma_N^x$ on the $Z$-polarized product. Physical time and generator normalization are the repository conventions. [Ring model](https://arxiv.org/abs/2605.29113) · [Coherent models and S120 boundary terms](https://arxiv.org/html/2610.18983v1#A10)

The two algorithms retain the physical-site variational frame used by Method A. Its preconditioner provides the baseline for both force solves. [Original Method A](../../two_ways_to_evolve_canonical_purification.md) · [Previous transition algorithms](../algorithms.md)

At each stage a paired-site tensor train represents the normalized Hermitian root $X$. Its square supplies $R=\mathcal L(X^2)$. Let $B$ denote the isometric gauge-fixed real two-site variation frame, $P=BB^\dagger$, $\mathcal S_X(Y)=XY+YX$, and $K=B^\dagger\mathcal S_XB$. On a specified compatible range the target velocities before radial removal are

$$
F_A=P\mathcal S_X^+ R,\qquad F_G=BK^+B^\dagger R .
$$

For a resolved ambient $Y$ satisfying $\mathcal S_XY=R$, the coordinate difference obeys $K(v_G-B^\dagger Y)=B^\dagger\mathcal S_X(I-P)Y$. Thus a complete compatible frame gives the same velocity under consistent null-space choices. A restricted frame can couple the discarded velocity back into the projected equation. Removing the radial component and rounding the force can modify either residual. At a restricted five-site pump test, the resolved Galerkin residual was $8.1\times10^{-15}$ before radial removal and 0.01385 after it. Increasing the number of Krylov iterations cannot resolve the latter discrepancy. [Force controls](results/frozen_resolved.json) · [Adaptive work audit](results/frozen_work.csv)

**S-PCG.** Keep the ambient unknown as an independent work MPO. Start with compatible transported force tensors, a model-assisted current-root proposal, or zero. Apply the original product inverse metric $M_A(Y)=WYW$, $W=\bigotimes_i W_i$ with the inherited one-site inverse-fourth-root floors and normalization. Rounded ambient products, residual replacement, and restarts control bond growth. On the diagonal ring a bounded-rank TT-cross approximation of $R_s/(2x_s)$ is an efficient additional initial guess. Validate its full ambient residual. Only after this solve project into the physical frame.

**S-II-P.** Contract $b=B^\dagger R$ and the action $v\mapsto B^\dagger\mathcal S_X Bv$ directly. Start from the transported coordinates or the projected common predictor. The product inverse metric is $M_G(v)=B^\dagger M_A(Bv)$. The experiments also test identity, Jacobi, two-site products and a positive approximation to the full Sylvester inverse based on local amplitude spectra. On truncated S120 the latter acts by a finite-counter MPO in the local occupation basis. No global ambient force is needed for that preconditioner. A complete middle patch can share a saturated Krylov kernel with S-PCG; its availability is checked against the actual active ranks.

Both solvers use PCG on a verified positive working operator and record fallback solves on other stages. A support-preserving regularization, a shift, a trust limit or finite iteration count can produce an inexact original force. The archived practical warm shifted solves include stages without an independently proven shifted spectral gap. Their post-solve residual and signed accuracy are empirical. An opt-in conservative policy tests the range or uses zero-start least squares with an explicit null-space convention. The stronger controls and truncated-force tests report the difference from each arm's own independent answer. [Shared backends](forces.py) · [Force study](forces.md) · [True residuals and source-compression allowances](results/frozen_forces.csv)

~~~text
Prepare the specified numerical root. Save and score time zero independently.
If the physical occupied range opens:
    apply one positive, short physical-channel expansion to the incoming root;
    select the positive root on newly occupied modes and retract;
    charge the opening and its full stored endpoint to the ledger.
For each trial step:
    build each stage from the incoming numerical state;
    form a temporary square, generator action, and two-site variation frame.
    A: solve for the ambient work MPO; record its residual; project the force.
    G: project the source; solve in tangent coordinates; lift the force.
    Remove the radial component, cut the force, and record original defects.
    Integrate, enforce the invariant, retract, and inspect the stored endpoint.
    Retry with smaller step or larger bond when the configured gate requires it.
    Commit state, prior, witness and certificate together on acceptance.
After the run, score the stored numerical roots against independent references.
~~~

The pump opens at $h_0=10^{-3}$ by the positive gain expansion in physical creation operators. S120 typically opens at $2^{-10}$ with a sparse positive Kraus expansion; the retained excitation order matters strongly. At a rank-deficient vacuum $Q\mathcal S_X(F)Q=0$ whereas $Q R Q$ can be positive and nonzero. A finite smooth force cannot supply this increment. An old witness with zero weight on $Q$ cannot select signs there. The opening or a witness seeded on the new range supplies that information. In our replay of the control with newly occupied fermion modes, the positive and sign-flipped branches had equal squares within $9\times10^{-16}$ but signed errors 0.000562 and 0.19950. The strict spin/pump checks compare the actual post-retraction sign or a fitted positive $HH^\dagger$ with the stored root. [Replayed branch control](results/verification.json)

## What changed the results

| Experiment | Measured consequence |
|---|---|
| Reproduce the odd-ring benchmarks | At $N=6$, bond four, the original endpoint was 0.05239574 for both arms. At $N=8$ it was 0.08729661 for A and 0.07512537 for G. Fresh replays agreed with archived root errors to better than $10^{-8}$. |
| Reproduce the S120 force failure | The historical underconverged projected trajectory gave signed error 0.399729, versus 0.001401 with the exact projected force. On the historical midpoint, 100 LSMR steps left relative forward error 0.9994. |
| Reproduce the pump instability | At $N=4,T=64$, the old unconstrained correction gave 0.867575; the matched trusted correction gave $2.58\times10^{-8}$. The separate 32-site dark-support control reproduced the reduction from about 0.320 to 0.184 at time 16. |
| Resolve two-site S120 correlations | On the six-site opening at 32 iterations, relative forward error changed from 0.0607 for product PCG and 0.00785 for identity to $1.93\times10^{-8}$ for the local-spectrum metric. Both arms had access to it. |
| Reduce the cost of preserving the S120 diagonal | A QR contraction of the row marginal reduced one six-site $T=32$ pair from 183/185 s to 44/45 s at the same every-step peak. At cap 16/work 64 the two arms took 23.1/23.9 s with peak $4.37\times10^{-5}$. |
| Separate S120 time integration from rank and solve errors | The six-site settings lost the signed branch at seven sites, reaching error 0.02381 by $t=0.005814$. A higher-order opening, tighter force and finer startup rescued the short interval through $1/256$ to $3.26\times10^{-7}$. |
| Test the pump's analytic help | Both methods can use two-point functions contracted from their **current numerical root**. Generic full-chart solves without this predictor reached peak $3.51\times10^{-5}$ at $N=4,T=16$. The physical loss split cost extra contractions in the tested regime. |

The prior balanced/unbalanced S120 endpoints and the new witness, metric, time, bond, support and solver ablations are available separately for each model. [Ring baselines and ablations](ring.md) · [Pump baselines and ablations](pump.md) · [S120 baselines and ablations](spin.md)

## Cost at matched accuracy

On the near-critical 14-site ring, both native methods cleared $10^{-3}$ at maximum physical step 0.14. The ambient solver took 544 s and the projected solver 88.6 s, with process high-water marks of 186 and 243 MiB. The ambient timing includes its two censored prefixes and restart work. This is a single paired comparison. At four S120 sites, cap/work 8/16 and $T=1/8$, the three-run medians were **9.23 s for A and 2.62 s for G**, at peak about $4.44\times10^{-4}$. Median RSS was 46.9 and 53.6 MiB respectively. At saturated cap 16 the timing ranges overlapped, and both reached $7.28\times10^{-7}$. At four pump sites through 16, native configurations meeting $10^{-4}$ had median times **18.13 and 11.60 s**, with overlapping individual ranges. Pump process memory includes its offline observer. Near-complete force spaces often eliminate the numerical difference between the arms. These timings establish specific tradeoffs in work, memory and accuracy; they do not establish a cross-model winner.

The table collection gives the minimum observed wall time at matched target, the best completed path at matched wall/RSS ceilings, endpoint-only thresholds, and the smallest realized state bonds and work caps supported by two actual meshes. Individual receipts include intermediate precompression ranks and all measured diagnostic costs. X marks in the figures indicate a censored run's attained score. Separate curves and tables retain finite-chart controls and online certificate costs. [Performance tables by model](performance.md) · [Matched configurations](results/paired_settings.csv) · [Outcomes at common budgets](results/matched_budget.csv)

![Runtime and process memory at matched signed error](figures/pareto.png)

![Size dependence and smallest tested bond reaching the target on two meshes](figures/size_and_bond.png)

![Common-root force convergence](figures/frozen.png)

## Representation, sign and certification

For a rank cap $\chi$, the largest discarded single-cut Schmidt norm is a necessary lower bound. The independently rounded reference TT gives an achievable error. The ring's increased bond requirement near the transition reference rate 0.44 is already visible in these reference quantities. At 14 sites and cap 32, the endpoint floor was $4.15\times10^{-4}$, the TT-SVD error $5.89\times10^{-4}$, and both resolved finite-algebra endpoints were within $6.0\times10^{-4}$. At four S120 sites and cap 8 the two measured errors at $t=1/8$ were 0.00044191/0.00044194 against a 0.00041435 floor. In the eight-site pump at bond four, the independent TT-SVD error fell from 0.1334 at time 1 to 0.00136 at time 64. The ambient trajectory still had signed error 0.2096 at 64. The early representational loss persists even after the physical root becomes easier to compress.

![Spatial compression at a common physical time](figures/compression.png)

The strict controllers charge one-step channel defects beginning at the incoming numerical $X^2$, the separate opening, and the final normalized, retracted endpoint. No exact reference is propagated in an update or used to repair the trajectory. The signed telescope adds an endpoint sign bound to accumulated unsigned local errors; a cumulative density bound and available spectral lower bounds supply additional alternatives. A rejected proposal leaves the accepted root and ledger intact. On the ring, an exact-integer/dyadic audit gives outward bounds for the stored binary tensors. Small coherent checkers use binary64 contractions/eigensolves and exact-arithmetic inequalities. These claims apply at accepted times. The study did not bound the continuous interpolating path between steps.

| Strict pair | Bound demonstrated through the stated horizon | Arithmetic |
|---|---:|---|
| Ring $N=6,T=8$ | Both terminal bounds below $2.57\times10^{-6}$; every endpoint passed the $10^{-5}$ gate | Integer and outward dyadic enclosures |
| Ring $N=8,T=8$ | Both terminal bounds below $1.57\times10^{-5}$; every endpoint passed the $10^{-4}$ gate | Integer and outward dyadic enclosures |
| Pump $N=4,T=16$ | Every accepted endpoint below $7.07\times10^{-6}$, observed peak $1.97\times10^{-7}$ | Binary64 |
| S120 $N=4,T=32$ | Every accepted endpoint below $3.68\times10^{-6}$, observed peak $7.32\times10^{-7}$ | Binary64 |

Positive witnesses are helpful when positive range needs establishing and a fit can distinguish branches. The tested strict small cases could instead use a direct sign check; the odd ring admits a native interval proof. Active fits can cost time without changing the trajectory. At larger coherent sizes the practical checks and offline signed scores leave global certification open. [Ring certificate, sign and invariant controls](ring.md) · [Pump controller costs](results/pump/strict.csv) · [Spin controller and witness controls](spin.md)

## Working configurations

- **Ring.** Start with two-site, exactly odd RK4 at maximum physical step 0.15 and early refined observations. Use residual-checked TT-cross followed by product-PCG for A, or warm product-PCG for G. Refine to 0.075 and increase the state and work caps separately. For a strict small-system claim use the outward telescope. At $N=16$ through 32 the attempted small-cap runs encountered wall limits or insufficient sign bounds. [Exact settings and refinements](ring.md)
- **Pump.** Use a short positive opening, the current-root predictor when available, a bounded correction, and an independent physical-time cap after the $\sqrt t$ startup. Enforce empty-dark support before the final TT cut and monitor leakage afterward. At six sites the accurate diffusion-scale configuration used state/work caps 36/64, meshes 0.065 and 0.045, and maximum physical step 0.55. A four-site generic control can replace the predictor with a sufficiently resolved force. Larger high-work attempts are time-censored and the completed low-work paths at eight and sixteen sites fail the accuracy targets. [Parameters and attainments](pump.md)
- **S120.** Use the original endpoint channels, positive high-order opening, integrating-factor RK4, the local-spectrum positive metric and current-root diagonal balancing. The six-site results support excitation order six, independent state/work caps 16/64 for $10^{-4}$, and 64/64 for a few parts in $10^6$. Use the finite-counter metric on truncated frames and recheck the early path. At 32 sites the low-work A/G trials already had lower bounds 0.07748 and 0.70155 at different attained times. Those results do not justify extrapolation to 64 or 128 sites. [Settings, held-out trials and limitations](spin.md)

The finite-ring data identify representation costs and finite solver effects. For the fermion pump, the physical result concerns Markov length at fixed positive time. S120 shares the initial CMI response; a fixed-positive-time algebraic tail remains unresolved in the cited paper. This study measures signed-root trajectory errors and representative information diagnostics. It does not isolate an additional critical divergence or a complexity exponent for either solver. [SWSSB physics](https://arxiv.org/abs/2605.29113) · [Fermion and S120 CMI results](https://arxiv.org/html/2610.18983v1#A10)

## Reproduction

The verification reconciled 438 native case records (160 ring, 136 pump and 142 S120), plus 150 separate enumerated ring controls. Of the native records, 336 reached the requested horizon. The full regression passed 426 tests and four executable benchmarks, including all 42 focused tests for this study. Selected tensors, raw force-stage journals and table and figure scripts are in this directory. The starting commit is `799d0ac267b4f55da1c2c82c04c44e00bf6eed39`. The benchmark host was an eight-core Apple M2 with 8 GiB RAM. BLAS used one thread per worker. Parallel grid trials shared the host. The tables retain failed trials, repeated timings and censored prefixes. A continuation carries the cost of its own prefix. Summing the case rows would count those prefixes twice. [Exact commands](reproduce.md) · [Software and hardware](results/environment.json) · [Integrated verification](results/verification.json) · [Regression log](results/regression.txt) · [Checksums](results/SHA256SUMS)
