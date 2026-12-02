# Root-only canonical-purification dynamics

On a smooth segment the stored Hermitian amplitude is $X$, the physical state is $X^2$, and the force satisfies

$$
S_X(F)=\mathcal L(X^2),\qquad S_C(V)=CV+VC.
$$

Each midpoint stage constructs its own $X^2$ from the stage tensors. The state passed to the next interval consists of $X$ and, for the two new methods, a Hermitian witness factor $H$ with $X\approx HH^\dagger$. The model’s analytic density and positive root are used to score the benchmarks. [Common driver](evolution.py)

## Method A uses the repository’s product preconditioner

The general preconditioner in `mpo_cp_force.product_preconditioner` forms one-site physical marginals of the stage root, takes their inverse quarter powers with the repository’s eigenvalue floor, and normalizes each local weight. If $W$ denotes their product, its action on a Sylvester residual is $r\mapsto WrW$. The force is computed by restarted preconditioned conjugate gradients, with the existing restart period of 12. The finite-chain benchmark uses the same weight construction and recurrence with untruncated ambient matrix products. A regression compares this solve against the repository MPO implementation on a correlated complex root. For singular $X$, the adapter removes the null–null gauge and also audits the residual against the full source.

The method projects this force into the two-site variation space and takes the repository midpoint step with polar retraction. A final same-bond rounding in real Pauli coordinates preserves Hermiticity after a degenerate Schmidt cut. The repository also has preparation-specific reference congruences for its correlated and parity examples. The comparison here uses its general marginal-product implementation, available for all three generators. [Upstream Method A](https://github.com/yijian-physics/canonical-purification-dynamics/blob/4af4c9f9d9f5dbc03e896508592563abb2a74839/two_ways_to_evolve_canonical_purification.md) · [Existing preconditioner and PCG](../scalable_cp_witness/code/mpo_cp_force.py) · [Benchmark adapter](method_a.py) · [Direct comparison test](tests/test_method_a.py)

## I. Davidson-inspired linear solves for both unknowns

The unknowns are an operator velocity $F$ and a factor increment $\delta H$. At each root stage and each witness Newton iteration the right-hand side is specified:

$$
S_X(F)=\mathcal L(X^2),\qquad S_H(\delta H)=X-H^2.
$$

For either equation write $S_C(Y)=b$. The Davidson idea used here is to expand a small search space with a cheaply preconditioned **linear residual**. In the matrix-unit basis the Sylvester diagonal is exactly $D_{ij}=C_{ii}+C_{jj}$. [Davidson’s original subspace construction](https://doi.org/10.1016/0021-9991(75)90065-0)

1. Evaluate $r=b-S_C(Y)$. Divide its entries by the regularized diagonal $D$ and orthogonalize the result twice against the retained directions. For positive semidefinite singular coefficients, QR identifies the null–null block in the finite-chain backend. Its incompatible forcing is reported separately.
2. Cache $S_C(V_j)$ for the orthonormal directions and solve the small real-coefficient least-squares problem minimizing $\|b-S_C(Y_0+\sum_j a_jV_j)\|_F$. Restart when the space fills. Stop according to the residual recomputed with the original $C$. These are linear least-squares solves at a fixed right-hand side.
3. Project the refined force at each midpoint stage. Update $X$ from the midpoint force, round at the state bond in a Hermitian basis, and normalize.
4. With that $X$ fixed, solve the second Sylvester equation with the same preconditioner. Backtrack $H+\eta\delta H$ after bond truncation and keep changes that reduce the actual witness distance. The witness fit leaves the smooth root trajectory unchanged.

The finite-chain solver stores operators of dimension $2^N$. The MPO solver approximates the diagonal inverse through a short polynomial, uses bounded-bond search directions and measures the residual after rounding. On singular problems ordinary diagonal preconditioning can introduce a component in the kernel. A range-preserving option and raw-residual controls expose that effect. [Linear solve](davidson.py) · [MPO algorithm and comparisons](mpo_davidson.md)

## II. Project the force and witness equations before inversion

At the coefficient $C=X$ or $H$, construct the real, gauge-fixed Hermitian MPS frame $B_C$ for the active two-site variations. Write the unknown as $B_Cv$. For the corresponding source $b$, solve

$$
\min_v\|K_Cv-B_C^*b\|_2,\qquad K_C=B_C^*S_CB_C.
$$

Zero-start, unpreconditioned LSMR applies the real symmetric projected operator through tensor contractions. The recorded diagnostics recompute both the projected residual and the full residual $\|S_C(B_Cv)-b\|_F$. A nearly zero projected residual can coexist with a substantial component outside the tangent space. Two midpoint solves advance $X$. At fixed endpoint $X$, projected Newton steps and a line search update $H$.

At doubled-site dimension $d=4$, the two-site coordinate dimension is $O(Nd^2\chi^2)$. The cost of each matvec, projection and retraction is polynomial in the system length and the participating bond dimensions. Total work also depends on convergence and the bond needed for the requested accuracy. A 32-site regression disables dense export through an entire MPO interval, including both force solves, support callbacks and the endpoint witness fit. The generic finite-chain support detector, event channel and independent benchmark scoring have different costs. [Projected solves](projected.py) · [MPS tangent frame](../galerkin_sylvester_tdvp/tangent_frame.py) · [Frame tests](test_projected.py) · [End-to-end MPO tests](tests/test_physical_mpo.py)

## Shared rank-opening update and the role of the witness

Let $P_0$ project onto the numerical kernel of the current $X$. Every finite force has $P_0S_X(F)P_0=0$. If $B=P_0\mathcal L(X^2)P_0$ is positive and nonzero, the physical opening starts with $\sqrt{\Delta t}\sqrt B$. The full generator fixes its size and direction. The opening handler checks the incoming root and trial midpoint on each interval. When a probe flags new support, a finite-channel check compares the old and new spectra at a common per-mode rank resolution. This criterion is independent of the smooth force-solver tolerance, so a small opening can continue to grow on later steps. Unconfirmed trial flags are retained in the diagnostics. A confirmed event consumes the interval using a finite channel on the current $X^2$. Its temporary channel output is discarded. The small-system implementation supports a Kraus-factor SVD and a generator-action backend.

For a newly populated channel eigenvector $u$, let $s>0$ be its root magnitude and $W=HH^\dagger$. Flipping its sign from positive to negative increases the squared distance to $W$ by $4s\langle u|W|u\rangle$. An old witness supported on the old range gives a tie in an orthogonal newly populated mode. The event enriches $H$ by $\Delta t^{1/4}B^{1/4}$ on the opening block. Positive witness weight can then resolve the sign. Remaining ties, including higher-order openings, use the principal positive channel root. The code records which signs the witness resolved in the channel eigenbasis and rechecks positivity after bond truncation. [Derivation, degenerate subspaces and numerical example](rank_opening.md) · [Detector and event step](rank_opening.py)

On smooth segments the measured distance $\|X-HH^\dagger\|_F$ bounds $\|X_-\|_F$ from above. A loose bound can arise from an inaccurate factor. The benchmarks also measure the actual negative part, root error, and the CMI of $X^2$ against independent references.
