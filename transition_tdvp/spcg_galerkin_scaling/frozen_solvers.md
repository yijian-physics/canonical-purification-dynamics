# Which part of the force error comes from projection?

An ambient solve and a tangent solve can converge to different velocities on the same incoming canonical root. On a healthy six-site SWSSB ring we find agreement to roundoff. On eight sites at bond four, the difference reaches **13.79%** at $\alpha=0.44$, $t=2$, for an independently prepared, compressed reference root. On accepted five-site fermion-pump roots at bond four, it reaches **2.61%**. These are local velocity measurements. The endpoint purification errors require integration and independent reference scoring.

![Same-input force and solver comparisons](figures/projection_and_solver_errors.png)

The first two panels track the order of projection and inversion. The eight-site ring panel uses reference resets solely for force evaluation. The lower left panel shows convergence on the historical S120 midpoint. The lower-right panels use accepted S120 and pump four-site roots at $t=.04$, their five-site roots at $t=.25$, and the six-site SWSSB root at $t=2$. Peak work bond includes products in the reconstructed physical residual.

## The two variational prescriptions

Use the real Frobenius product $\langle U,V\rangle=\operatorname{Re}\operatorname{Tr}(U^\dagger V)$. Let $F_*=\mathcal S_X^+R$, $R=\mathcal L(X^2)$ and $\mathcal S_X(Y)=XY+YX$. Here $B$ is the isometric real Hermitian two-site frame, $P=BB^*$, $Q=I-P$, $K=B^*\mathcal S_X B$, $b=B^*R$. The ambient-projected force is $F_{\rm A}=Ba$, $a=B^*F_*$. The Galerkin force is $F_{\rm G}=Bg$, $g=K^+b$. Root normalization removes the common radial component after the solve, $D_X F=F-X\langle X,F\rangle$ for $\|X\|_F=1$.

Orthogonality of $F_*-PF_*$ to the tangent space gives the ordinary least-squares minimizer $F_{\rm A}$. For strictly positive $X$, differentiating the quadratic loss along every tangent variation gives $B^*\mathcal S_X(Bg-F_*)=0$. This gives $F_{\rm G}$ as its unique minimizer. For Hermitian $E$, cyclicity of the trace gives $\langle E,\mathcal S_X E\rangle=2\operatorname{Tr}(XE^2)$. For positive singular $X$, this loss can vanish on a nontrivial kernel. On a compatible range the Euclidean minimum-norm solution fixes the gauge. If the physical source has a kernel component, it has no exact Sylvester derivative. The physical channel determines a rank opening. Signed $X$ can give an indefinite quadratic form, and opposite-sign eigenvalue pairs can produce additional null modes.

On the invertible compatible range, subtract $Ka$ from $b$ to obtain $g-a=K^{-1}B^*\mathcal S_X QF_*$. A large discarded force can therefore have negligible impact when its image stays outside the tangent space. With independent spectral cutoffs in the two problems define $e=R-\mathcal S_XF_*$, and let $K^+$ be the retained inverse. Direct substitution yields

$$
g-a=K^+B^*\mathcal S_XQF_*+K^+B^*e-(I-K^+K)a .
$$

The last two terms account for ambient source loss and the tangent null gauge. The residual $b-Kg$ measures lost projected forcing. The exact controls retain spectral magnitudes above $10^{-12}$ times each operator's own largest magnitude. For an orthonormal frame and strictly positive $X$, every Rayleigh quotient of $K$ lies between the ambient extremal eigenvalues. Hence $\kappa_2(K)\leq\kappa_2(\mathcal S_X)$ on that space. A retained-spectrum ratio for a signed or singular root needs its own range and cutoff. A product density alone can have exponentially disparate eigenvalues.

## Operator implementation

Each gauge-fixed two-site variation block factorizes into a left orthogonal complement and a right orthonormal suffix with its free physical site. At an odd-supported root, the isometric prefix and suffix spaces are invariant under separate row and column parity. The code contracts the prefix and suffix parity actions once. In the real Pauli representation the row action and its complex conjugate give the column action. Projecting each leg onto their four joint eigenspaces allows only pairings whose total charges are both odd. Conjugate unequal-charge pairs contribute orthonormal real and imaginary coordinates. Equal-charge sectors admit a real basis. The adjoint reverses the same local transformations. This enforces both sides of $P_{\rm odd}YP_{\rm odd}$ even for Hermitian coherences. The tests check against an independent dense orthogonal projection and verify $B^*B=I$.

For a trial $v$, the native operator decodes $Bv$, sweeps the local superoperator for left multiplication by $X$, and contracts with the frame adjoint. Hermiticity gives the anticommutator after taking twice the real coordinates. The product preconditioner contracts $B^*[W(Bv)W]$, where the site factors of $W$ are the existing regularized inverse fourth roots of the one-site density marginals. This is SPD on an isometric frame. The Jacobi comparator uses fixed left and right environments to compute the diagonal of $K$ in the full orthogonal variation coordinates. It inverts the floored magnitude and restricts the inverse action to the joint charge space. After charge rotation this is a compression of a positive diagonal inverse. Its floor is $\max(10^{-14},10^{-8}\max_i|K_{ii}|)$.

PCG uses a verified positive lower bound on $X$ on the whole admitted support. Small validation solves can also diagonalize $K$, verify positivity and compatibility, and explicitly restrict the preconditioner to the retained orthogonal range. Native zero-start LSMR provides an indefinite or unidentified-range fallback. Its iterates are orthogonal to the exact kernel in exact arithmetic. Without explicit range data its iteration and residual stopping rules do not impose a sharp spectral cutoff. In the small explicit fallback, restricted LSMR removes the same numerical kernel as E-II. The raw historical LSMR comparator retains its original stopping rule. Direct eigen-decomposition, a measured residual divided by a verified occupied gap, and curvature monitoring are distinct safeguards. The production native loop checks curvature, recomputes the original residual and reports the full Sylvester residual. The small explicit-range route allocates a dense projected operator and has an eight-million-complex-entry cap on frame columns.

## Frozen physical inputs

The common source is reconstructed from the same stored numerical root for each method. Historical checkpoints preserve the original unconstrained frame, including parity leakage where present. Accepted SWSSB snapshots use the row-and-column odd frame. Coherent comparisons use the full Hermitian frame without an additional dark-mode projector. The recorded relative prescription discrepancy is $\|D_X(F_{\rm G}-F_{\rm A})\|_F/\|D_XF_{\rm G}\|_F$. Iterative discrepancies use the corresponding exact prescription as denominator. Inverse-conditioning, kernel defects, ordinary and weighted losses, full and projected residuals, absolute differences and direction norms are available for every state in [the frozen data](results/force_comparisons.jsonl).

| Incoming root | Shared time(s) | Relative used-velocity discrepancy |
|---|---:|---:|
| Accepted SWSSB, $N=6$, bonds 4 and 8 | 0.2, 0.5, 2, 8 | Below $1.0\times10^{-14}$ across the 32 sampled roots |
| Pump, $N=4$, bond 2, ambient/projected trajectory | .04 | 4.20% / 4.23% |
| Pump, $N=4$, bond 2, ambient/projected trajectory | .50 | 0.64% / 0.56% |
| Pump, $N=5$, bond 4, projected trajectory | .04, .25, .50 | 2.07%, 2.61%, 2.08% |
| Pump, $N=6$, bond 4, projected trajectory | .04 | 2.74% |
| S120, $N=4$, bond 2, ambient/projected trajectory | .04 | 1.68% / 1.62% |
| S120, $N=5$, bond 4, projected trajectory | .04, .25, .50 | About 0.03%, 0.05%, 0.12% |

For the 32 accepted six-site SWSSB inputs, solving in the full frame then masking agreed with the genuine joint-charge answer within $3.6\times10^{-13}$ relative. Invariance and accurate inversion explain why an after-the-fact mask can work for these particular snapshots. The restricted solver enforces support at every Krylov step. As a separate check, applying the legacy ambient tangent projector and the new frame to the same exact ambient force changed the used velocity by at most $4.2\times10^{-15}$ relative on the pump and $5.0\times10^{-15}$ on S120. The historical unconstrained S120 midpoint at $t=0.0673499$ provides an example of a different failure. After 100 LSMR iterations its relative projected residual was 0.004671 and its used-velocity error was **0.999409**. On the same matrix, product PCG reached $1.03\times10^{-12}$ in 28 iterations. Identity CG required 57 iterations and Jacobi PCG required 60 at the same stopping tolerances.

The most ill-conditioned historical SWSSB A0 root has $\kappa_{\rm retained}\simeq3.00\times10^{10}$. The block-identity check itself has relative residual $3.49\times10^{-6}$ there. On accepted S120 and SWSSB inputs its maximum relative residual is $4.1\times10^{-14}$; it reaches $1.22\times10^{-9}$ on an ill-conditioned accepted pump input. These numbers give an accuracy scale for physical interpretation of very small discrepancies.

## Do the ring and general quantum frames agree?

At $t=2$ we initialized an independent local experiment by compressing the exact positive diagonal reference into an odd tensor train. The odd-diagonal E-II solution is expanded into the full quantum joint-charge frame. Its failure to lie in that frame is below $5.3\times10^{-15}$ absolute in all twelve cases. Applying the **general quantum** $K$ to the projected candidate gives a coefficient residual. Dividing its norm by $2\min_{\rm odd}X$ bounds the absolute coordinate error by $4.5\times10^{-14}$ across the grid. This bound treats the reported floating-point contractions and input minimum as numerical quantities. Separately, actual native quantum product PCG agrees with the specialized E-II velocity within $1.1\times10^{-11}$ absolute. The general and diagonal E-A velocities agree within $5.4\times10^{-15}$. [Cross-frame data](results/ring_quantum_cross.jsonl)

| $N$, bond | $\alpha=0.15$ | $\alpha=0.44$ | $\alpha=0.80$ |
|---|---:|---:|---:|
| 6, 4 | $1.2\times10^{-15}$ | $7.7\times10^{-16}$ | $4.9\times10^{-16}$ |
| 8, 4 | 8.50% | 13.79% | 4.72% |
| 8, 8 | $3.3\times10^{-15}$ | $1.5\times10^{-15}$ | $1.8\times10^{-15}$ |

The entries compare E-A to E-II after radial removal. The eight-site, bond-four result establishes that a healthy near-critical ring can have a sizable intrinsic discrepancy. Both neighboring sampled rates also have nonzero discrepancies. Its size dependence, strong bond dependence and finite observation time preclude a thermodynamic transition inference.

An independent coherent control uses a five-site odd-projected positive product operator and a parity-preserving Hermitian dissipator. The two-site tangent frame at bond four discards 32.14% of $F_*$. Feedback $\|B^*\mathcal S_XQF_*\|/\|b\|$ is 10.16% and the used velocities differ by 6.09%. E-A minimizes ordinary error (0.63451 versus 0.64447), while E-II minimizes the weighted quadratic (0.08960 versus 0.09518). A scalar root on the same odd sector with the same source discards 60.24% of $F_*$, yet gives only $1.6\times10^{-15}$ relative velocity difference. The scalar Sylvester operator leaves every admitted subspace invariant. [Control definitions](projection_controls.py) · [Measurements](results/projection_controls.jsonl)

## Attained accuracy and work

Seven iteration budgets (4, 12, 24, 48, 100, 240, 800) are tested with common tight stopping criteria and a zero start on each explicit frozen system. At an error target, the table uses the first tested budget that attains the target, then records its actual iteration count. A cell without a hit is censored. Nine historical states needed the indefinite or incompatible fallback. Eight use the same raw LSMR problem for all metrics. The remaining pump state uses an explicitly restricted least-squares solve that removes 49 discarded tangent modes for each preconditioned arm. The target measures velocity against the exact numerical retained inverse, including common radial removal. [Matched-accuracy rows](results/matched_force_accuracy.csv)

On the first 83 accepted primary snapshots, at relative forward target $10^{-6}$, LSMR, identity CG, product PCG and Jacobi PCG attained the target on 82, 83, 83 and 82 cases. Their median iteration counts among hits were 24, 12, 12 and 19. At $10^{-9}$ all four attained the target on 80 cases, with medians 29.5, 18, 12 and 20. These are descriptive statistics of this repeated-state grid. They include truncated iteration budgets and conditioning effects. The projected-product metric helps on the selected historical S120 midpoint and saves iterations on several healthy inputs. Its two additional tensor sweeps have a cost, so a lower iteration count does not guarantee less elapsed time.

As a separate native measurement, S120 $N=4$, bond 16, $t=.04$ took 117, 34, 18 and 39 iterations at requested relative residual $10^{-7}$ for LSMR, identity, product and Jacobi, respectively. Their common-radial relative forward errors were approximately $7,5,1,7$ times $10^{-7}$. The measured peak work bond was 256. On the $N=5$, bond-four pump at $t=.25$ the corresponding counts were 151, 34, 29 and 35 with peak work bond 64. Tightening product-PCG to $10^{-10}$ changed its used velocity by $6.63\times10^{-7}$ relative there and reduced its forward error to $3.4\times10^{-10}$. Native LSMR exhausted 160 iterations at the tighter setting. The native tests use the numerical physical occupied minimum only as a small-system positivity check; the large native trajectory tier uses its own guard. [Timing, original residuals, work bonds and tightening](results/native_frozen_costs.jsonl)

An ambient solve is also sensitive to conditioning. At the $N=4$, full-bond pump snapshot at $t=.04$, stopping product PCG after the 100-iteration diagnostic budget left relative velocity error 0.01352 and original absolute residual $1.41\times10^{-6}$. Even a converged solver at $t=.25$ had $6.51\times10^{-4}$ relative velocity error at requested relative residual $10^{-7}$. Global trajectory comparisons must control the achieved accuracy in both prescriptions.

## Complete-frame validation on coherent trajectories

The separate S-II-P-full control checks whether the real two-site frame has exactly $4^N$ coordinates. In that case every Hermitian variation is available, and a change to the physical eigenbasis gives a diagonal projected Sylvester operator with eigenvalues $x_i+x_j$. We identify the resolved pairs by the same relative cutoff and rotate the marginal-product congruence into that basis. Positive retained spectra use PCG. Signed retained spectra use zero-start LSMR. This still iterates on the force equation, even though the physical diagonalization makes each operator application cheap. Resolving the range, passing dense physical matrices and checking the original Frobenius residual make this a small-system validation arm. At an incomplete stage it delegates to ordinary S-II-P and records the backend selection. The shared midpoint controller, rank-opening channel and witness are unchanged.

At $N=5$, bond 16, $t=.04$, S120 completed with CP error 0.000196636 using complete coordinates, compared with 0.000196637 for native S-II-P and 0.000196660 for S-PCG. For the pump the complete-coordinate run stopped at $t=.00942177$ of .04. All 490 recorded solves used positive-range PCG. At the last incoming state, 800 iterations left absolute residual $9.57\times10^{-7}$ against the public tolerance $8.59\times10^{-7}$. Reducing the step to its minimum left that force equation unchanged. The signed CP error at the last accepted state was $5.18\times10^{-5}$. The corresponding S-PCG run reached .04 with $1.81\times10^{-4}$ CP error. The independent E-A spectral control reached .04 with $1.72\times10^{-4}$. The censored pump value cannot be compared as an endpoint result.

At $N=6$, S120 complete-frame PCG reached $t=.004$ at bonds 16 and 64 with CP errors $6.14\times10^{-5}$ and $1.03\times10^{-4}$. The pump stopped at .001 with bond 16 and at .001766 with bond 64. The former used signed LSMR. All 334 recorded solves in the latter used positive-range PCG. In each case the final 800-iteration solve exceeded the public original-residual tolerance. All six complete-frame jobs stayed in verified complete coordinates at every force solve. At the same six-site settings, S-PCG stopped at .001 for both S120 bonds. The pump reached .004 with bond 16 and CP error $6.06\times10^{-5}$ using the ambient arm’s signed Davidson fallback at every stage. With bond 64 the ambient pump used PCG and stopped at .001. Thus either implementation can exhaust its force budget even when projection order is immaterial on the verified complete frame. These short dense-validation cases do not establish long-time performance. Individual archives in the general results include every stage selection, iteration budget, original residual and rejection. Run the following from the repository root.

~~~sh
python3 -m transition_tdvp.spcg_galerkin_scaling.general full_validation --workers 2
python3 -m pytest -q transition_tdvp/spcg_galerkin_scaling/test_full_frame.py
~~~

## Reproduce the frozen analysis

Run from the repository root after generating the accepted fixed-grid checkpoints. Historical snapshots are already deposited in the previous comparison package. Each numerical command can run with a single BLAS thread.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m transition_tdvp.spcg_galerkin_scaling.frozen_comparison --group all --workers 2
python3 -m transition_tdvp.spcg_galerkin_scaling.frozen_native
python3 -m transition_tdvp.spcg_galerkin_scaling.projection_controls
python3 -m transition_tdvp.spcg_galerkin_scaling.ring_quantum_cross
python3 -m transition_tdvp.spcg_galerkin_scaling.plot_frozen
python3 -m pytest -q transition_tdvp/spcg_galerkin_scaling/test_projected_solver.py
~~~

Use the frozen driver's refresh flag to replace existing measurements. The figure reads only deposited measurements. Native timings include local machine load, allocation and summation order. The cross-checks and offline error scores use physical state arrays at finite sizes; they are validation work.
