# Adaptive spatial S-II-P

[Report](REPORT.md) · [Protocol](POLICY.md) · [Failure analysis](DIAGNOSTICS.md) · [Source](../compact_siip/adaptive.py)

## Solver interface

The numerical input is a signed Hermitian root $Y$ with $\|Y\|_F=1$ in open MPO form, even for periodic generators. Each site has shape $(\chi_L,4,\chi_R)$ with the physical row and column paired in that order. The Liouvillian has shape $(w_L,4,4,w_R)$ with output before input. Supply physical time points in increasing order, including the starting time. For example, in Python from the repository root,

```python
from transition_tdvp.compact_siip.adaptive import evolve, expose, Policy
from transition_tdvp.dynamical_markov.model import generator, terms, TIMES, X

H, L = terms(5, .5)
path, log = evolve(None, [0., *TIMES], generator(5, H, L),
                   strings=(H, L), policy=Policy(), seconds=180)
assert log["status"] == "complete"
one_channel, channel_log = expose(path[-1][1], {0: X, 2: X}, .125)
assert channel_log["status"] == "complete"
```

Use `evolve(cores, times, generator)` for supplied positive-time states and general generators, including nonunitary jumps. The optional all-zero start uses short Hermitian Hamiltonian strings and unitary jump strings spanning at most four sites. The channel interface takes a product unitary and positive exposure. Adapters define the physics, times and output scoring. In particular a complete B reconstruction uses all its channels on a copy of its own A checkpoint. The solver receives no label, reference or loss measurement.

## Prediction, projection and rank

For a physical generator $\mathcal L$, differentiation of $Y^2=\rho$ gives the Sylvester equation $\{Y,V\}=\mathcal L(Y^2)$. The predictor sums the **physical insertions** of all one-site velocities before testing its defect. For small current bonds with suitable strings, choose the cheap path only after testing numerical invariance of the exterior bases under the adjoint operations. Its initial two-site residual must be below $10^{-5}$ relative to the projected source, with floor $10^{-12}$. For each RK step check that exterior leakage stays below $10^{-6}$ and site solve residuals stay below $10^{-5}$. On failure discard that trial and use the coupled method at the last accepted state. The initialization probe is charged separately in `predict_s`. General generator MPOs enter the coupled path directly.

Write $B$ for an orthonormal two-site frame in Hermitian Pauli coordinates. The left-gauge complement removes duplicate variations. A second projection off the right Schmidt span isolates genuinely new directions on each bond. The final block needs both projections. [The diagnostic](../compact_siip/defect.py) separates their joint norm from the remaining one-site norm. It also supports an untruncated physical QR check on small enough contraction networks.

The coupled equation uses the **whole** frame, including the retained tangent. Let $A v=B^*\{Y,Bv\}$ and $b=B^*\mathcal L(Y^2)$. For a predictor $Bv_0$, solving $A\delta v=b-Av_0$ and adding $v_0$ gives the same equation as $Av=b$. We use the latter with a zero initial guess to avoid inheriting unsupported null components. [A direct test](adaptive_test.py) builds the small projected matrix independently from decoded basis operators and compares both solutions for a positive, well-conditioned root. In singular cases the fitted equation need not select a unique velocity.

Real MINRES works on contractions with the current MPO, with up to 48 iterations and target $2\times10^{-5}$. It checks the unshifted residual. We remove the radial component, round the velocity at up to twice the stored cap, and retract every trial by real Hermitian TT-SVD and normalization. The local discarded tails select individual bond dimensions. A soft limit of twice the largest accepted bond so far, at least eight and at most the hard cap of 80, can trigger a second compression using the full cap when the fractional cut exceeds $1.01\times2.5\times10^{-5}$. The cap can still bind. Neither the cut nor the solve residual is a global error bound.

Every 24 explicit coupled forces, starting at the first, the online check recomputes $A(B^*V_{\rm rounded})-b$ and separates both sectors. This is a diagnostic of the reprojected velocity. The [offline tests](DIAGNOSTICS.md) also contract the actual rounded velocity, including any component outside the frame. The global criterion always scores the signed state after retraction. There is no positivity projection.

## Time and support

The all-zero opening applies symmetric Hamiltonian rotations around a product of short jump additions $Y\gets Y+\sqrt{h\gamma}\,U Y U^\dagger$, followed by compression and normalization. This positive seed approximates a support opening. Its error is scored at $h=.001$ and tested at half duration. The general transfer inputs retain their prescribed initial clocks.

The coupled RK4 controller bounds $h\|k_1\|$ by .2. The midpoint difference $h\|k_3-k_2\|/6$ is a curvature indicator with threshold .001. On rejection keep $k_1$, reduce the step and recompute the two middle stages. Compression retries only redo the truncation. The accepted-step history includes the cumulative retries and calls. A time or workspace stop returns only the available prefix with a non-complete status. Shortfalls at the Krylov iteration cap are logged separately. All such work counts toward the timing.

For bath channels the update tests for a numerically closed two-direction space first. For an involutory adjoint, $Y$ and $UYU^\dagger$ interchange. Use their span only with negligible overlap and mixed cubic moment. [Orbit projection](../compact_siip/orbit.py) contracts the Gram and cubic tensors on the full input MPO, solves the projected Euler opening by backtracked Newton iteration and evolves the resulting small projected equation with normalized RK4. The MPO is reconstructed at each accepted exposure by a direct sum across the changed interval. This procedure has no split location or halves as inputs. The reference can use an independent analytic channel.

Otherwise an invariant small-bond state can use the original one-site exposure solver. For the remaining involutory conjugations, set $d=(1-e^{-2u})/2$ at exposure $u$ and use a finite-increment projected equation,

$$
B_Z^*\left\{\frac{Z+Y}{2},Z-Y\right\}
=d B_Z^*(UY^2U^\dagger-Y^2).
$$

The left anticommutator equals $Z^2-Y^2$. Seed with the normalized sum $Y+.65\sqrt d\, UYU^\dagger$. At each trial project the mismatch $(1-d)Y^2+d\,UY^2U^\dagger-Z^2$ and solve against $\{Z,\cdot\}$ in the current frame. Retract the correction and stop at update norm below $8\times10^{-5}$ or after six iterations. This is an inexact projected Newton iteration with the frame held fixed per solve. Internal trials are not intermediate physical times. The accepted full exposure, conjugations and channel prefixes are all scored. An explicit RK exposure is available for comparison. No singular time-local generator is integrated across the pole.

## Work and memory

The [streaming action](../compact_siip/real_action.py) reuses the decoded tangent structure within each solve. [The general source](../compact_siip/source.py) contracts the Liouvillian without building $Y^2$ as a dense array. The guard $16w\chi^3>6\,000\,000$ estimates the leading contraction in elements. It is a resource limit. Total RSS includes other allocations. The solver stores accepted MPOs for trajectory checks, so history storage grows with the number of steps as well as the squared bonds.

[Bounded tiles](../compact_siip/tiles.py) reorder these same contractions when both exterior arms of a pivot fit into at most four paired sites apiece. Each arm has at most 256 paired configurations. Contractions stream a pivot row/column slice and can form a dense tile as large as $256\times256$. This is a deliberate fixed bound on local work. Increasing the arm limit with system length would introduce exponential cost. Longer chains use the general streaming kernels. Neither path assembles a full-chain root, a full tangent basis or the coupled Sylvester matrix. Dense input preparation, small-system observers and full-core controls have separate exponential costs.

Only the sparse generator factors survive between stages. A change of root invalidates the tangent frame, including on rejected trials. Across eleven successive seven-spin frames, three alternating [cache checks](accuracy_data/assembly.csv) gave median setup and source time of 75.2 ms [74.3–85.0] with reuse versus 91.3 ms [90.4–98.3] without. Generator setup fell from 18.27 to 1.85 ms. Rebuilding the basis still took 24.34 ms with reuse. All projected sources agreed to recorded precision. This microbenchmark excludes integration and scoring.

## Controlled changes

![Signed errors and spatial ranks at three caps with error versus cost on the short grids](accuracy_data/controls.png)

The left and center panels compare seven-spin A with the same step controller. The right panel uses the shorter interacting grids, one run per point. All percentages in the figure are raw signed Frobenius distances times 100. Dashed lines mark 1%.

* At $T=1.2$, cap 20 gives .055561 and cap 32 gives .011102, even though no projected solve missed tolerance at 32. Cap 48 reaches rank 40 and .002533. At $T=.2$ cap eight already works for both pilot sizes. Choosing it from the short test alone would be misleading.
* At seven spins through .2, cutting the Krylov budget to 12 gives .013038 and 41 misses. A diagonal shift of .0001 gives .002561 but misses the original tolerance on all 46 forces. Tightening the curvature and motion limits gives .002473 versus .002452 at default settings. Relaxing the compression tolerance to .0003 reaches .002469 and bond 21 on this short interval. These are sensitivity tests.
* The held-out case uses seed 7241 for complex local rotations around $Z$ and independent uniform coefficient multipliers in $[.85,1.15]$. Seven-spin A reaches 1.2 at peak .002714 and stored bond 64. Its observer exponentiates the sparse physical Liouvillian on the full density vector and computes the principal root independently.

[Trial summary](accuracy_data/grid.csv) · [All 338 scored states](accuracy_data/steps.csv.gz) · [Audit and figure](accuracy_audit.py)

### Spectral control

[Small projected controls](accuracy_data/filter.csv) independently build the 448-dimensional Galerkin matrix at the five-spin opening. At .001 the Frobenius distance from the basis Gram matrix to the identity was $2.73\times10^{-14}$. A cutoff at $10^{-9}$ times the largest eigenvalue retained 336 positive directions, giving a physical relative defect of $9.95\times10^{-7}$. Raising that threshold to .001 retained 185 and raised the defect to $8.48\times10^{-5}$. A .0001 shift gave $9.60\times10^{-4}$. Unshifted matrix-free MINRES gave $3.29\times10^{-6}$. We kept scale-relative filtering in the tiny one-site solves and avoided the cost of building and diagonalizing the coupled metric in production.
