# Inverting the force equation on a fixed numerical root

On the six-spin SWSSB trajectory that changes parity, the Davidson force followed the spectral ambient force closely through the large growth of the velocity. On the four-spin S120 trajectory that changes sign, a 100-iteration Galerkin solve missed almost the entire force at an earlier midpoint. A third example, the four-site fermion pump at bond two, isolates a difference between the two projection prescriptions even when both linear systems are accurately solved. These comparisons use identical saved root tensors and sources. The source is always $R=\mathcal L(X^2)$. [Saved tensors](results/snapshots/) · [Force records](results/frozen_forces.jsonl)

## Spectral and projected inverses

For $X=U\operatorname{diag}(x_i)U^\dagger$, the matrix units in that basis diagonalize $S_X(Y)=XY+YX$. The ambient least-squares minimizer of minimum Frobenius norm has entries
$$
 (U^\dagger F U)_{ij} =
 \begin{cases}
 (U^\dagger R U)_{ij}/(x_i+x_j), & |x_i+x_j|>\tau,\\
 0, & |x_i+x_j|\leq\tau .
 \end{cases}
$$
The absolute threshold is $\tau=10^{-12}\max_{ij}|x_i+x_j|$. The retained signs of both $X$ and its Sylvester spectrum enter this inverse. Source components on discarded pairs give the incompatible residual. This includes a pair of *opposite*, individually nonzero eigenvalues of a signed root. Every record gives the smallest retained magnitude, condition estimate, nullity, null-source norm and recomputed residual. E0/E1 use an uncapped conversion to MPO before the same two-site projection with its existing numerical rank threshold.

For the Galerkin solve, construct exactly the original gauge-fixed two-site frame $B$ in the real orthonormal Pauli-string basis of Hermitian matrices. Contract the canonical prefix, left-gauge complement, unrestricted second site and suffix for every frame block. Transform these columns to ordinary matrix elements. The spatial index order agrees with the original interleaving. Form $K_{ij}=2\operatorname{Re}\operatorname{Tr}(B_i^\dagger X B_j)$ and $b_i=\operatorname{Re}\operatorname{Tr}(B_i^\dagger R)$. Diagonalize $(K+K^T)/2$, apply the same relative cutoff to its own spectrum and return $B K^+ b$. The range condition and gauge apply in this coordinate space. We record both $\|B^*(S_XF-R)\|_2$ and $\|S_XF-R\|_F$. Here $K^+$ solves the projected equation, which in general has a different objective from minimizing the full residual over tangent vectors.

The following operations are repeated on each frozen root.

```text
F = ambient_spectral_inverse(X, R)
F1 = B (B* F)
F2 = B projected_spectral_inverse(B* S_X B, B* R)
F3 = existing_LSMR_force(X, R)
compare F1, F2, F3, their residuals, and their null components
project PCG, Davidson and exact ambient forces through the actual legacy routine
compare those velocities again after applying its actual radial subtraction
```

The frame includes the radial direction. Ambient TDVP subtracts $X\operatorname{Re}\langle X,F\rangle$ after projecting. Method II uses its decoded Galerkin velocity directly and normalizes after adding it. The records include the comparison with the native conventions, both differences after a common radial removal, and the difference between the real-frame projector and the legacy routine. Exact Galerkin Newton increments for the witness use the same construction at $H$ and source $X-H^2$. In trajectory runs a full-dimensional frame allows an ambient spectral solve in its unitarily equivalent coordinates. **All frozen records explicitly materialized and diagonalized $K$**, including these full-frame controls. The largest measured Frobenius defect of $B^*B-I$ was $4.67\times10^{-14}$. Tests compare a dense column action with the tensor-frame decode and a partial-frame spectral solve with the original matrix-free LSMR operator. [Solvers](solvers.py) · [Frozen driver](frozen.py) · [Tests](test_solvers.py)

## Measured discrepancies

The columns below are Frobenius norms. The first difference measures the projection prescription. The second measures the LSMR error on the very same Galerkin equation. The last column compares Davidson and the spectral ambient inverse after their actual common TDVP projection and radial subtraction. A frozen state from production arm I or II is labeled with its origin.

| Saved state | Time | Frame dimension | Exact Galerkin force norm | Projection discrepancy | LSMR error | Davidson velocity error |
|---|---:|---:|---:|---:|---:|---:|
| SWSSB I, endpoint | 0.2 | 448 | 0.497 | 1.32e−15 | 8.73e−10 | 3.77e−15 |
| SWSSB I, endpoint | 5.2 | 448 | 0.675 | 3.25e−13 | 0.640 | 7.27e−14 |
| SWSSB I, trial midpoint | 5.5 | 448 | 495.3 | 1.35e−10 | 491.2 | 3.85e−11 |
| SWSSB I, endpoint | 5.6 | 448 | 5077 | 1.97e−9 | 4295 | 1.09e−9 |
| SWSSB A0, endpoint | 7.0 | 448 | 0.158 | 2.04e−7 | 2.05e−7 | 1.02e−8 |
| S120 II, trial midpoint | 0.067350 | 256 | 159.2 | 4.85e−10 | 159.1 | 8.18e−6 |
| S120 II, endpoint | 0.071704 | 256 | 40.52 | 7.63e−12 | 0.193 | 1.01e−5 |
| S120 II, trial midpoint | 0.076659 | 256 | 5.114 | 5.09e−14 | 1.09e−6 | 8.64e−7 |
| S120 II, first negative endpoint | 0.081615 | 256 | 4.929 | 2.48e−14 | 1.77e−6 | 1.64e−6 |
| Fermion I, bond 2 | 0.022361 | 96 | 8.844 | 0.41995 | 4.26e−6 | 2.01e−6 |

![Relative force differences on individual checkpoints of the SWSSB I and S120 II trajectories](results/frozen_force_errors.png)

Each marker is a force evaluation at a saved endpoint or trial midpoint. A hollow marker flags a solver that missed its stopping condition. Lines connect the sampled evaluations for readability. Relative errors divide by the corresponding exact force norm with floor $10^{-14}$. The plotted vertical scale is linear around zero and logarithmic above $10^{-14}$. [Figure script](plot_frozen.py)

**SWSSB.** At $t=5.2$ an independent Bartels–Stewart solve agreed with the spectral force within $1.78\times10^{-13}$. By $t=5.6$ the force norm itself had grown to 5077 on the measured trajectory. The Davidson velocity still agreed with the exact ambient TDVP velocity to $2.16\times10^{-13}$ relative. At that checkpoint the alternative PCG solve flagged nonpositive curvature on the signed input, and the alternative Galerkin LSMR solve used its budget. These alternatives were evaluated on an I trajectory. For the A0 state at $t=7$, PCG converged in eight iterations and its velocity differed from E1's by $1.25\times10^{-8}$, despite a retained ambient condition number of $3.00\times10^{10}$. The independent Schur force on this state agreed with the spectral force within $1.72\times10^{-14}$. Single-stage agreement leaves room for earlier errors and for different nonlinear trajectories.

The SWSSB frozen records track even-row weight and off-support norm at each algebraic operation. At $t=5.0$ the fraction of squared norm in even rows was $2.26\times10^{-5}$ for the root, $9.75\times10^{-7}$ for the source and 0.268 for the spectrally inverted force. At $t=5.2$ the three fractions were 0.000480, 0.000191 and **0.948**. Tangent projection and radial removal retained this large even component. For the actual used velocity $V$, the unnormalized even mass of an additive probe $X+hV$ equals its incoming even mass plus $2h\operatorname{Re}\langle P_{\rm even}X,P_{\rm even}V\rangle+h^2\|P_{\rm even}V\|_F^2$. At $t=5.2$ its linear coefficient was $3.35\times10^{-18}$, consistent with parity conservation, while its quadratic coefficient was 0.432. A half-step probe with $h=0.1$ has normalized even weight 0.00477 before storage truncation. By the $t=5.5$ trial midpoint the incoming even weight was already 0.972. This identifies amplification of leakage by inversion on the numerical root and a finite-step source of further leakage. The full midpoint endpoint also depends on its second force evaluation and retraction.

**S120.** At the earlier $t=0.067350$ midpoint the stored root was positive, with minimum eigenvalue $6.17\times10^{-5}$. The two-site frame spanned all 256 Hermitian coordinates. The projected LSMR relative residual was $4.67\times10^{-3}$ after 100 iterations, and its force difference was 99.94% of the exact Galerkin force norm. A separately constructed Kronecker linear system solved by SVD agreed with the spectral ambient force to $7.71\times10^{-13}$ relative. At the subsequent $t=0.076659$ midpoint, the LSMR error was already down to $1.09\times10^{-6}$ absolute. This later accurate solve started from an already perturbed root; the sign crossing cannot be attributed just to the last midpoint's instantaneous residual. Full-frame projection contributes only numerical error in these evaluations.

**Fermion.** At bond two the two-site frame had dimension 96 out of 256. The projection-prescription difference is 4.748% of $\|F_2\|$. Applying a common radial removal changes the absolute difference from 0.419946 to 0.419943. The actual legacy and real-frame projections of the ambient force differ by $1.80\times10^{-14}$. The exact projected residual is $9.13\times10^{-15}$, while its full residual is 0.20447. Tightening the relative pseudoinverse cutoff from $10^{-12}$ to $10^{-14}$ or loosening it to $10^{-10}$ left both exact forces unchanged on this input. This example resolves a genuine projection effect at finite bond.

The raw records additionally include the repository's MPO Davidson search (work bond 16, polynomial degree four, restart eight, budget 40) and the A+ two-proposal predictor evaluated on an independently propagated incoming physical density. That density is supplied only to the A+ predictor. All force comparisons use a common dense-generated right-hand side. The separate `native_II_roundoff` entry measures LSMR repeated with the original MPO-generated physical source and tensor contractions. On already unstable and underconverged stages, tiny changes in the right-hand side/representation can change a finite Krylov iterate. At the SWSSB $t=5.6$ endpoint, for example, the relative source difference was $1.31\times10^{-14}$ and the relative LSMR velocity change was 0.0116. The raw data report each method's realized gauge components and absolute/relative distances. Singular systems are solved only on their retained ranges. At the final SWSSB I checkpoint reducing the spectral cutoff to $10^{-14}$ admitted an extra near-null Galerkin direction and changed the projected force by 0.00118. Such cutoff sensitivity limits the physical interpretation of additional digits.

## Reproduction

Run at the repository root. Use single-thread BLAS to match the deposited measurements. The saved snapshot files contain the incoming numerical witness at endpoints or a lagged factor at a midpoint. A0 has an event-local factor and no persistent smooth witness.

```sh
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -m transition_tdvp.exact_solver_comparison.snapshots
python3 -m transition_tdvp.exact_solver_comparison.frozen --workers 2
python3 -m transition_tdvp.exact_solver_comparison.plot_frozen
python3 -m pytest -q transition_tdvp/exact_solver_comparison/test_solvers.py
```
