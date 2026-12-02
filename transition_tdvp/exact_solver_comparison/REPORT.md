# Which errors survive exact Sylvester inversion?

**The six-spin SWSSB and four-spin S120 failures have different causes.** On the SWSSB ring at the reported critical rate, an accurately inverted force amplified tiny errors in the occupied symmetry sector. Algorithm I ended with a positive root in the orthogonal sector. Enforcing odd support throughout evolution reduced its final root error from 1.41421 to 0.05239 on the same mesh and bond. On S120 an iteration-limited solve missed nearly the entire force at an earlier midpoint. Solving the projected equation exactly reduced the final root error from 0.39973 to 0.0014013. Squaring the failed S120 root hid most of the error.

**Active witness correction helped most when the independent physical density was available and the bond could represent the answer.** The fixed-grid hybrid A+ reached final errors of $1.51\times10^{-6}$ on S120 and $9.15\times10^{-8}$ on the fermion pump. At critical SWSSB its error was 0.05113, close to A0’s 0.05239 and above the 0.04469 representation floor. A+ missed its requested certificate at many intermediate times. With root-only information, guarded witness feedback also rescued unstable trajectories. On SWSSB, applying the feedback during evolution improved the state. Correcting the sign of the already positive final root could not recover lost physical weight.

**The controlled six-spin evidence for greater critical difficulty is a larger bond requirement.** At bond eight, refinement restored approximately second-order time convergence. The four-site fermion root also converged after one physical rank opening, although the infinite-chain model has infinite Markov length at every fixed positive time. These finite systems cannot determine a thermodynamic failure threshold. [SWSSB model and transition](https://arxiv.org/pdf/2605.29113) · [Coherent fermion and spin models](https://arxiv.org/pdf/2610.18983)

![Canonical-root error through time on all three models](results/root_trajectories.png)

## Methods and information available to each algorithm

The stored Hermitian operator is $X$, its vectorization is the purification candidate, and its physical state is $\rho_X=XX^\dagger=X^2$. Differentiating the square gives

$$
\mathcal S_X(F)=R_X,\qquad \mathcal S_C(Y)=CY+YC,\qquad R_X=\mathcal L(X^2).
$$

Each smooth force uses its own numerical stage, including when that stage has drifted off the true support. Scoring references are evaluated separately. Only A+, its predictor-only control and A0 with the hybrid corrector use an independently propagated physical density. The predictor-only control uses the incoming density. The corrector also receives the physical endpoint. No arm receives a future canonical root for updating the state.

| Arm | Force calculation | Root and witness treatment |
|---|---|---|
| A0 | Repository marginal-product preconditioner and restarted PCG, then two-site projection | Legacy polar retraction and Hermitian rounding. A witness is constructed at a rank event. This is the baseline previously called A in the transition study. |
| I | Linear Davidson residual expansion on the ambient equation, then two-site projection | Hermitian rounding and passive Davidson witness |
| II | Unpreconditioned LSMR on the two-site Galerkin equation | Hermitian rounding and passive projected witness |
| E0 / E1 / Ep | Ambient spectral pseudoinverse followed by the legacy two-site projection | E0 uses Hermitian rounding. E1 uses A0’s polar retraction. Ep takes the absolute value of the uncompressed Hermitian candidate, then rounds. |
| EII | Spectral pseudoinverse on the same real tangent frame as II | Same integration, retraction and passive LSMR witness as II |
| Aw / Ew | A0 / E1 force and polar predictor, respectively | A persistent root-only witness proposes guarded active endpoint repairs. Exact-witness variants change the linear solver alone. |
| A+ | Original-style anchor-preconditioned predictor | Reference-assisted warm start, factor fitting, density-defect correction, reconstruction and endpoint bound |

Additional arms switch I and II between passive, active and disabled witness modes. A0+target applies the A+ endpoint procedure to A0’s predictor. A+-predictor uses the anchor predictor alone. Each state and carried witness have the tabulated bond cap. The finite-system controls use dense matrices to isolate numerical errors. [Case definitions](run.py) · [Evolution and instrumentation](trajectory.py)

### Exact force, projection and update order

Diagonalize $X=U\operatorname{diag}(x_i)U^\dagger$. In that basis set $F_{ij}=R_{ij}/(x_i+x_j)$ for resolved denominators, and zero otherwise. The default cutoff is $10^{-12}$ times the largest absolute denominator. This is the minimum-Frobenius-norm inverse on the resolved range. The code records the source in the excluded subspace, including opposite-sign null pairs, the retained condition, and the recomputed ambient residual. Negative eigenvalues of the stage root enter the equation with their actual signs.

Let $B$ be the isometric, real Hermitian two-site variation frame and $P_T=BB^*$. The same-stage comparisons use

$$
F_1=P_T\mathcal S_X^+R_X,\quad F_2=B(B^*\mathcal S_X B)^+ B^*R_X,\quad F_3=Bv_{\rm LSMR}.
$$

EII solves the projected equation with both the operator and the source projected before inversion. It diagonalizes the real symmetric Galerkin matrix, using its own spectrum for the relative cutoff. Frozen comparisons explicitly check the frame isometry, Hermiticity, null space, full and projected residuals. When the frame spans all Hermitian matrices, the trajectory solver may use the equivalent ambient spectral inverse. The frozen comparisons retain the explicit matrix. Ambient forces are converted to MPOs without an imposed state-bond cap, and the numerical export error is measured. [Solvers](solvers.py) · [Direct Schur/SVD checks, radial conventions and frozen measurements](force_diagnostics.md)

~~~text
At the incoming root, and again at its provisional midpoint, probe for rank opening.
Confirm a candidate using the physical channel from the accepted incoming root.
If confirmed, consume the entire interval with the common opening update.
Otherwise form R from the current stage's square and solve the specified equation.
For an ambient solve apply the legacy two-site projector and remove the radial component.
For II/EII use the Galerkin velocity, including its radial direction before normalization.
Retract X + h*k1/2 for the midpoint, then X + h*k2 for the endpoint.
Apply the arm's witness policy and score the actual stored root.
~~~

The legacy polar retractor first compresses and normalizes the candidate, takes its left polar magnitude, then recompresses, normalizes and restores Hermiticity. Ep takes the absolute value of the Hermitian candidate before the first bond truncation. Taking $|X|$ preserves the uncompressed $X^2$. Positive-part projection $X_+$ generally changes it. The two positive-branch arms can agree where truncation is negligible and differ sharply at a restricted bond.

At a rank opening no finite force produces $Q R_X Q\ne0$ on the kernel of $X$. The shared physical channel acts on the incoming $X^2$. The factor seed adds $h^{1/4}(Q R_X Q)^{1/4}$ on the opening block. Reversing a positive root eigenvalue $s$ on mode $u$ increases the squared distance to $HH^\dagger$ by $4s\|H^\dagger u\|^2$. Principal positivity settles unresolved ties. The code measures signs after storage truncation and records old, seeded and blind witness modes. [Common event algorithm](../rank_opening.md)

### Restoring the active witness

The original witness extension compares a fitted predictor with the previous state, uses an independently propagated physical defect to update the factor, reconstructs $X$ and checks an endpoint bound. We restored these operations, including the repository’s factor-to-root reconstruction. The original prepared-state anchors and Jensen inverse metric are channel-specific. Here the proposal anchor is $\tau=0.95\rho_{\rm in}+0.05I/d$. Its regularization supplies search directions. Endpoint bounds use the independent physical target itself. [Original procedure](../../scalable_cp_witness/code/scalable_cp_witness.py) · [Source-by-source comparison and adaptations](witness_methods.md)

~~~text
A+  Apply the anchor congruence to R, then once to the Sylvester residual.
    Retract the resulting two-site midpoint prediction in Hermitian coordinates.
    Fit the previous factor to that prediction. At the independent endpoint density,
    retain the better bound from this prediction and the previous accepted pair.
    Propose delta H = tau^(-3/8) (rho_target - X^2) tau^(-3/8) / 4.
    Try lengths 1, 1/2, 1/4, recovering and normalizing the root from the factor product.
    Keep a decrease of the bound after truncation, with at most six correction passes.
    Flag a missed 1e-5 tolerance and carry the best finite candidate on the fixed grid.

Aw  Fit the previous factor at fixed A0 candidate by solving H delta H + delta H H = X - H^2.
    Backtrack, round the factor and retain decreases in actual witness distance.
    For a resolved negative component, propose the normalized, rounded factor product.
    Accept only if both negativity and witness distance decrease by more than 1e-12,
    physical trace-norm displacement is at most 0.01, and known forbidden-sector
    weight rises by at most 1e-12. Otherwise retain the raw root and the fitted monitor.
~~~

Three damped Newton steps are allowed in the root-only fits. Exact and iterative fits use the same candidate, old witness, damping, truncation and acceptance rules. The smooth witness distance $w=\|X-HH^\dagger\|_F$ bounds $n_-=\|X_-\|_F$. The unrestricted best PSD approximation is $X_+$ with factor $H_{\rm oracle}=\sqrt{X_+}$ and distance $n_-$. We also report the achieved distance of a compressed oracle factor. A bond-limited global optimum need not be this compression.

With $E=X^2-\rho_{\rm target}$, the original full-rank bound and the gap-free bound are respectively

$$
e_{\rm CP}\le 2w+\|E\rho_{\rm target}^{-1/2}\|_F,\qquad
e_{\rm CP}\le 2w+\sqrt{\|E\|_1}.
$$

The second follows by writing $X=|X|-2X_-$ and applying Powers–Størmer to $|X|$ and the true positive root. A+ uses the tighter applicable bound. The first requires a fully resolved positive physical spectrum. Singular states retain the full trace-norm defect, including outside-support weight. These are a posteriori floating-point measurements. On a positive wrong-sector control, $w=0$ and both actual error and gap-free bound equaled $\sqrt2$. On a signed full-rank noncommuting control, actual error was 1.233, linear bound 2.544 and gap-free bound 2.538. [Certificate calibrations](results/certificate_controls.jsonl)

## Independent references and scores

For the periodic SWSSB ring we propagate populations with the sparse classical generator and take the entrywise positive square root in the physical $X$ basis. For the open fermion pump the Gaussian reference preserves the dark mode. The native spin test uses complete cells with initially maximally mixed auxiliary spins. For S120 the commuting-channel reference includes both crossing-bond endpoint channels of an infinite-chain interval. The A+ density comes separately from an odd-population matrix exponential or a sparse Lindblad exponential starting at the common input. DOP853 integration supplies a third check. Across eleven cases, the largest Frobenius density difference between the scoring reference and the A+ propagator was $1.21\times10^{-15}$. Tight DOP853 agreed within $3.15\times10^{-14}$. Replaying 63 original trajectories reproduced every compared final root error and force-flag count. [Reference checks, tolerances, boundaries and observable conventions](reference_checks.md) · [Replay data](results/original_replay.jsonl)

The primary error is $e_{\rm CP}=\|X-X_{\rm ref}\|_F$, with no freedom to change signs. We also measure the full trace norm of the density error (without a factor of one half), Frobenius density error, trace drift, the minimum root eigenvalue, $n_-$, and $e_{\rm abs}=\||X|-X_{\rm ref}\|_F$. Expanding the squared norms for $X=X_+-X_-$ gives

$$
e_{\rm CP}^2-e_{\rm abs}^2=4\operatorname{Tr}(X_-X_{\rm ref}),\qquad
\|X-|X|\|_F=2n_- .
$$

Across all 10,574 stored records the largest absolute residuals of these identities were $1.24\times10^{-14}$ and $3.33\times10^{-15}$. At final time the maxima were $3.33\times10^{-15}$ and $1.11\times10^{-15}$. The largest absolute final trace drift was $7.11\times10^{-14}$. We compute the maximum discarded reference Schmidt tail over cuts as a lower bound at the given bond, and the direct and normalized TT-SVD errors as achievable comparisons. [Scoring and symmetry truncations](diagnostics.py) · [Reference spectra at endpoints and midpoint times](results/reference_spectra.jsonl.gz)

## Final-state comparisons

A dash denotes absence of a persistent smooth witness. Flags count attempted smooth force stages whose solve missed tolerance or encountered unresolved forcing. A+ uses a fixed two-term prediction with no iterative stop criterion. Its endpoint certificate failures are reported separately. Finite flagged updates are carried on the fixed grid. Positive magnitudes below $10^{-12}$ are displayed as “<1e-12”. The data retain full precision.

### SWSSB on the six-spin odd ring

Uniform odd initial ensemble, $\alpha=0.44$, $\chi=4$, 40 steps of 0.2 to $T=8$. CMI uses buffers on both sides of the test site and the full exterior. Global parity can contribute to this CMI even for simple roots. The records include defect density, antipodal two-flip fidelity and off-diagonal coherences.

| Arm | CP error | Density trace norm error | Absolute-root error | Negative norm | Witness distance | Even weight | Force flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 0.052388 | 0.080003 | 0.052388 | 0 | — | &lt;1e-12 | 0 |
| I | 1.4142 | 2 | 1.4142 | &lt;1e-12 | 1 | 1 | 0 |
| II | 0.079609 | 0.043398 | 0.079609 | 0.053839 | 0.088338 | 0.0056992 | 33 |
| E0 | 0.077961 | 0.050619 | 0.077961 | 0.055357 | — | 0.0050719 | 0 |
| E1 | 0.52059 | 0.50221 | 0.52059 | 0 | — | 0.24995 | 0 |
| Ep | 1.3801 | 1.9921 | 1.3797 | 0.0017085 | — | 0.99606 | 0 |
| EII | 1.4121 | 1.6108 | 1.0944 | 0.70711 | 1.1374 | 0.50843 | 5 |
| Aw | 0.052389 | 0.08001 | 0.052389 | &lt;1e-12 | 0.00039424 | &lt;1e-12 | 0 |
| Ew | 0.052393 | 0.080011 | 0.052393 | &lt;1e-12 | 0.0003944 | &lt;1e-12 | 0 |
| A+ | 0.051127 | 0.055007 | 0.051127 | 1.4622e-05 | 0.0066181 | 8.6242e-08 | 0 |

The order-one error for I is physical. The retained odd component had norm $1.25\times10^{-14}$, below the resolution for normalizing a projected state. The final full trace-norm density error was 2. The sign contribution to squared CP error was $2.16\times10^{-14}$ and the off-diagonal root norm was $4.52\times10^{-13}$. The witness distance of 1 was a loose positivity bound. The event at $t=6.8$ occurred after the state had entered the wrong sector. II also leaked, ending with even weight 0.00570 and negative norm 0.05384. Its $e_{\rm abs}$ was essentially its signed CP error because the affected directions overlap little with the reference.

**Where the sector error grows.** At $t=5.0$, I had even weight $2.26\times10^{-5}$. The squared Frobenius fraction in even rows of the source was $9.75\times10^{-7}$. That fraction in the exact inverse force was 0.268. At $t=5.2$ the state, source and force fractions were 0.000480, 0.000191 and 0.948. The tangent projection and radial subtraction retained that 0.948 fraction. The exact used velocity gave an even-mass derivative of $3.35\times10^{-18}$, but its squared even norm was 0.4315. A finite trial of length 0.1 therefore reached even weight 0.004773 before compression. At the actual $t=5.5$ midpoint, Davidson’s used velocity differed from E0’s by only $3.85\times10^{-11}$. This identifies amplification by the inverse followed by finite stepping on an off-support input. The first numerical perturbation that seeded leakage is unresolved. [Frozen force and even-mass measurements](force_diagnostics.md)

A0 and E1 agree on both full-bond coherent tests to the accuracy quoted below. On the coarse ring they finished at 0.05239 and 0.52059 despite sharing a retraction. At the saved A0 state at $t=7$, the PCG and exact velocities differed by just $1.25\times10^{-8}$ despite a retained condition number near $3\times10^{10}$. E0 reduced I’s 1.41421 error to 0.07796 on the principal mesh, yet changing the cutoff or halving the step could restore the order-one failure. For spectral cutoffs $10^{-10},10^{-12},10^{-14}$, the coarse-grid final errors were 0.09468, 0.07796 and 1.41421. Those are end-to-end sensitivity measurements. A small difference on one frozen solve cannot account uniquely for a later nonlinear trajectory difference.

**Enforcing support during evolution.** We used a block TT-SVD that retains odd bra and ket support at the same total bond and permits coherences. A second version enforces both odd support and diagonality. Both brought I, II, E0 and Ep to 0.05239, with zero forbidden weight after retraction. The combined constraint brought EII from 1.4121 to 0.05239. Diagonality alone left I at 1.41421. The unconstrained final state had too little odd weight for retrospective projection to recover the run.

The direct, unnormalized TT-SVD error and the Schmidt lower bound both equaled 0.0446904 at this endpoint. Refining unconstrained E0 at bond four gave 0.07796, 1.65796, 0.05264 and 0.05290 at steps 0.2, 0.1, 0.05 and 0.025. At bond eight the same refinement gave $2.39\times10^{-5}$, $5.61\times10^{-6}$, $1.36\times10^{-6}$ and $3.36\times10^{-7}$. The rate comparison below uses E0 at $T=8$ and step 0.05. The bond-four control enforces odd support. The bond-eight control uses the ordinary Hermitian retraction.

| Scrambling rate | Reference floor, bond 4 | Odd-support CP error, bond 4 | CP error, bond 8 |
|---|---:|---:|---:|
| 0.15 | 0.027042 | 0.029238 | 1.7807e-06 |
| 0.44 | 0.04469 | 0.052638 | 1.3624e-06 |
| 0.8 | 0.024952 | 0.027737 | 7.3517e-07 |

Unconstrained I also reached 1.4142 at $\alpha=0.80$ on the coarse mesh. At eight spins, starting from a local perturbation of each stationary distribution at 0.44, E0 gave 0.07596, 0.006256 and 0.001496 at bonds 4, 8 and 16 after two steps to 0.5. The floors were 0.06457, 0.005998 and zero. Direct TT-SVD errors were 0.08486, 0.005998 and about $2\times10^{-15}$. Other bond-four states can improve on that direct TT-SVD. A+ gave 0.07670, 0.006118 and $3.42\times10^{-8}$. The largest hybrid gain came where the root fit the available bond. The eight-spin sweep used ambient exact controls. The explicit Galerkin construction is limited to eight million complex frame entries, so EII at larger bonds was studied on the smaller chains.

### S120 spin jumps on a four-site interval

The common bridge reaches $t=0.001$ from the $Z$-polarized product state. Then 48 geometrically spaced physical-time intervals reach 0.5. The operator bond is 16. The default iterative budget is 100 at relative tolerance $10^{-7}$.

| Arm | CP error | Density trace norm error | Absolute-root error | Negative norm | Witness distance | Force flags |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 0.0014013 | 0.0022199 | 0.0014013 | 0 | — | 0 |
| I | 0.0014013 | 0.0022199 | 0.0014013 | 0 | &lt;1e-12 | 0 |
| II | 0.39973 | 0.0024336 | 0.0014492 | 0.19987 | 0.64249 | 67 |
| E0 | 0.0014013 | 0.0022199 | 0.0014013 | 0 | — | 0 |
| E1 | 0.0014013 | 0.0022199 | 0.0014013 | 0 | — | 0 |
| Ep | 0.0014013 | 0.0022199 | 0.0014013 | 0 | — | 0 |
| EII | 0.0014013 | 0.0022199 | 0.0014013 | 0 | &lt;1e-12 | 0 |
| Aw | 0.0014013 | 0.0022199 | 0.0014013 | 0 | &lt;1e-12 | 0 |
| Ew | 0.0014013 | 0.0022199 | 0.0014013 | 0 | &lt;1e-12 | 0 |
| A+ | 1.5131e-06 | 1.9387e-06 | 1.5131e-06 | 0 | &lt;1e-12 | 0 |

At cap 100, II first had a negative endpoint at $t=0.081615$, with minimum eigenvalue $-0.007384$. At $T=0.5$ it had $e_{\rm abs}=0.00144924$, with sign contribution **0.15978143 to squared CP error**. Its largest CMI error over measured endpoint buffers was only $5.03\times10^{-6}$ nats. Taking the absolute value at the end removes most of the final root error while preserving its physical density. The remaining physical error and the earlier inaccurate evolution are measurable. Running E1 and Ep through the whole trajectory gave 0.00140134 for each. They coincide here to displayed precision. Their different operation order mattered on the low-bond ring.

**Exact projected inversion isolates the iterative failure.** At the actual $t=0.0673499$ midpoint on the failing II run, the frame spanned all 256 Hermitian coordinates and the exact Galerkin force had norm 159.21. The two exact prescriptions differed by $4.85\times10^{-10}$, while cap-100 LSMR differed from the exact projected force by 159.11. An independent Kronecker-system SVD agreed with the ambient spectral force to $1.23\times10^{-10}$. At the later midpoint just before the first negative stored endpoint, the LSMR discrepancy on the already altered input was only $1.09\times10^{-6}$. Checking only the last solve would miss the earlier failure. Raising the cap to 240 at the same tolerance reduced final error to 0.0014100 (47 of 96 stages flagged). Cap 800 at $10^{-9}$ gave 0.00140134 (17 flagged), matching EII and E0. At 24, 48 and 96 steps E0 gave 0.006889, 0.001401 and 0.000329.

![Signed and absolute root errors, sector leakage, witness distances and stage residuals](results/sign_sector_solver.png)

### Four-site coherent fermion pump and its spin realization

The open-chain jumps are $c_j^\dagger+c_{j+1}^\dagger$. A dark orbital remains empty. The main table uses the same seeded physical-time mesh and bond as S120. The paper proves infinite Markov length at fixed positive time for the infinite fermion chain. For S120 it establishes an algebraic **initial** CMI susceptibility. Its fixed-positive-time asymptotic tail remains open. [Main text and Supplement SX](https://arxiv.org/html/2610.18983v1)

| Arm | CP error | Density trace norm error | Absolute-root error | Negative norm | Witness distance | Force flags |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | — | 0 |
| I | 0.0015345 | 0.0019044 | 0.0015345 | 1.5144e-07 | 3.031e-07 | 0 |
| II | 0.0015345 | 0.0019045 | 0.0015345 | 1.4307e-12 | 1.5656e-11 | 0 |
| E0 | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | — | 0 |
| E1 | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | — | 0 |
| Ep | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | — | 0 |
| EII | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | 1.5504e-11 | 0 |
| Aw | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | 1.5516e-11 | 0 |
| Ew | 0.0015345 | 0.0019045 | 0.0015345 | &lt;1e-12 | 1.5515e-11 | 0 |
| A+ | 9.1458e-08 | 7.9139e-08 | 9.1458e-08 | &lt;1e-12 | &lt;1e-12 | 0 |

With the bridge disabled, all three original methods and the spectral controls missed the vacuum opening. Its kernel source norm was 4 and the final errors were 0.10938 after four steps to 0.002. On the same grid with opening enabled, A0 gave 0.0008130 and E0/EII gave 0.0008115. On the longer run the 0.001 seed increased channel rank from 1 to 8. The old witness tied seven occupied signs, the leading seed reduced the count to four, and the positive channel root settled those four. Its stored negative norm was $1.93\times10^{-16}$ and its independent CP error was $8.14\times10^{-16}$. No further bridge was accepted on the full-bond E0 trajectory. The final dark-root defect was $3.47\times10^{-14}$ for E0 and $1.52\times10^{-7}$ for I. The E0 errors on 24, 48 and 96 steps were 0.006974, 0.001535 and 0.000361. In the native three-cell, six-qubit spin check to $t=0.04$, A0, I, II and E0 gave 0.001045, 0.000997, 0.000997 and 0.000997 at bond 64.

At a smaller bond, projection order mattered even when both solvers converged. On the bond-two fermion snapshot at $t=0.0223607$, the frame had 96 of 256 real coordinates. The two exact projected velocities differed by 0.41995 (4.75% relative), while LSMR differed from the exact Galerkin velocity by $4.26\times10^{-6}$. Equalizing the radial convention changed 0.41995 to 0.41994. This example isolates a projection-before-inversion discrepancy. [All frozen backends, gauges and residuals](results/frozen_forces.jsonl)

![Step-size and bond refinement against independent positive roots](results/bond_time_refinement.png)

![Projection-order and iteration errors on the same numerical states](results/frozen_force_errors.png)

## What witness feedback changes

**Physical endpoint correction versus choice of predictor.** The table crosses the polar/PCG and original-style anchor predictors with the hybrid corrector on the principal meshes. A+-predictor already has access to the incoming physical density. The two correction columns also use the independently propagated endpoint density.

| Model | A0 | A0+target | A+-predictor | A+ |
|---|---:|---:|---:|---:|
| swssb | 0.052388 | 0.051745 | 1.2514 | 0.051127 |
| s120 | 0.0014013 | 1.4459e-06 | 0.090925 | 1.5131e-06 |
| fermion | 0.0015345 | 5.1907e-05 | 0.008396 | 9.1458e-08 |

A+ accepted 45, 262 and 288 factor corrections on SWSSB, S120 and the fermion pump, respectively. The final bounds were 0.24777, $3.03\times10^{-6}$ and $2.81\times10^{-4}$. Its $10^{-5}$ bound passed at 0 of 40, 8 of 48 and 0 of 48 **smooth** endpoints. Both coherent opening seeds were checked separately. A strict bound at every requested time would already fail at 0.2 or 0.001 without retries. This study carries the best candidate and records the misses. S120 and fermion A+ reached transient errors of 0.01480 and 0.00745, each larger than A0’s worst error on that grid. Final accuracy and full-trajectory accuracy give different assessments.

**Root-only intervention.** On the coarse ring, Aw accepted one repair and finished near A0’s error of 0.05239. Ew also accepted one repair, changing E1’s 0.52059 to 0.05239. Active repair with the I or II predictor accepted four updates in each case and ended at 0.05239. Disabling a passive fit reproduced the corresponding root trajectory on the tested smooth segments. On S120, II-active accepted one repair at the first negative endpoint and reached 0.001384 despite 69 flagged force stages. Aw and Ew accepted zero repairs on S120. Switching only the linear witness solver from Davidson to spectral in Aw/Ew left their endpoint errors unchanged at the displayed precision. These are interventions during evolution. An individual repair can slightly increase the physical-reference CP error at the same instant.

**Frozen witness fits.** At S120’s first negative endpoint the optimal PSD distance was 0.007384. The previous factor had distance 0.05061. Ambient and projected, exact and iterative, all reached about 0.007484 after three damped steps. On the failing final endpoint all four instead stayed at 0.64249, although the compressed oracle attained 0.19987. Iterative and exact increments agreed to $2.83\times10^{-8}$ relative in the ambient comparison and $1.20\times10^{-9}$ in the projected comparison. On SWSSB’s wrong-sector endpoint the inherited fit stayed at 1 while the compressed oracle reached 0.0001631. A good witness for that wrong positive root still supplies no physical-sector correction. [Same-candidate witness fits](results/frozen_witness.jsonl) · [Witness derivation and safeguards](witness_methods.md)

![Physical-target corrections, witness fits and error certificates](results/hybrid_witness.png)

## Conclusions and limits

For the SWSSB trajectories, retaining the exact occupied symmetry sector through each retraction addresses the measured physical failure. Checking global parity commutation or endpoint positivity admits an entirely even state. The protected runs at bond four identify extra representation cost near the reported transition. At full diagonal bond, the critical run converges normally under time refinement. Three rates and two small dynamical sizes cannot establish thermodynamic critical scaling of algorithmic error.

For S120, the force magnitude and its stability under tightening the solve are informative near a small Sylvester denominator. A retry with a larger iteration budget or shorter time interval is warranted when a large inverse response is unresolved. A projected residual alone is not a force-error bound. For the fermion pump a physical opening and preservation of the dark support are essential. An independent-density witness corrector is effective for high final accuracy when that density is available. Its returned bound and its history determine which checkpoints actually reached the requested tolerance.

The exact solvers are resolved-range, finite-dimensional diagnostics. Near a signed or singular root, results depend on the cutoff, numerical library and incoming trajectory. The fixed-endpoint sign identity and same-state force comparisons isolate specific effects. End-to-end differences do not give a unique additive decomposition. We did not run adaptive A+ bond enlargement and bisection, large-chain exact evolution or a thermodynamic extrapolation. The next informative experiment is a strict retrying A+ run with sector-preserving storage, comparing the bond and step required for a **verified** global CP tolerance across sizes and rates.

## Reproduce and inspect

The study started on `research/tdvp-force-transition-tests` at `6a583f2`. The implementation and numerical results are pinned to the data commit used by this report. [Starting revision](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/6a583f254b286bcbce7e974e7d3fe77bf6e24518) · [Implementation and numerical data at 0ab8b48](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/0ab8b4855f8622e25f3fce004cd78bd27a04b5df)

Run from the repository root. The recorded environment was arm64 macOS with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2. A degenerate or nearly singular cutoff can change the exact path of an unstable low-bond trajectory across numerical libraries.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=transition_tdvp.exact_solver_comparison
python3 -m "$p.references"
python3 -m "$p.replay" --workers 2
python3 -m "$p.snapshots"
python3 -m "$p.frozen" --workers 2
python3 -m "$p.frozen_witness"
python3 -m "$p.run" primary sector swssb witness coherent size additional rate_controls hybrid_controls --workers 3
python3 -m "$p.summary"
python3 -m "$p.spectra"
python3 -m "$p.plot_trajectories"
python3 -m "$p.plot_frozen"
python3 -m "$p.plot_witness"
python3 -m pytest -q transition_tdvp galerkin_sylvester_tdvp/tests/test_frame.py galerkin_sylvester_tdvp/tests/test_solver.py
~~~

The endpoint index contains all 215 distinct trajectories with step, bond, tolerances, flags, accepted repairs, certification and sector diagnostics. Each compressed JSONL holds the initial state, any preparation interval, measured stage residuals, scores before and after endpoint fitting, retraction diagnostics and reference representation floors. The frozen NPZ files preserve the numerical tensor gauges as well as dense matrices. Solver and sign tests include full-rank, singular compatible and incompatible problems, opposite-sign null pairs, explicit tangent-frame checks, oracle and certificate bounds, passive noninterference, fixed-bond parity support and physical rank opening. [Endpoint index](results/endpoints.csv) · [Stage and endpoint measurements](results/trajectories/) · [Frozen inputs](results/snapshots/) · [Test output](results/validation.txt)
