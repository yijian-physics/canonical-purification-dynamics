# Unified adaptive S-II-P

The implementation evolves one Hermitian physical-site tensor network, $X$, with $\rho(X)=X^2$ and $\|X\|_F=1$. Its numerical state consists of that root, a previous force used as an optional initial guess, the step size and a bond ceiling. Model adapters supply physical contractions and an initial positive opening; [one driver](adaptive.py) supplies integration and rejection, and [one solver](solver.py) supplies the projected linear correction.

## Project first and solve the actual equation

At every Runge–Kutta stage, construct the gauge-fixed physical two-site frame $B_X$ and solve

$$K_Xv=b_X,\qquad K_Xv=B_X^\dagger\{X,B_Xv\},\qquad b_X=B_X^\dagger\mathcal L(X^2).$$

All operands come from the current numerical stage. The real Hermitian frame has $O(N\chi^2)$ coordinates at fixed physical dimension. The root and source may be multiplied by the same scalar to avoid volume-dependent underflow. The reported relative residual is measured against the original projected source, including when a predictor is supplied.

A short right-preconditioned Arnoldi iteration minimizes the residual of this equation on its search space. Double modified Gram–Schmidt and a small least-squares solve handle indefinite or singular projected operators without requiring a successful positivity proof. No normal equation, ambient Sylvester solve, eigenvalue solve, or automatic switch to a second iterative solver is required. Optional damping penalizes the physical correction norm; its default is zero. Restart and total direction limits bound storage. An incompatible source is reported through its residual rather than silently declared solved.

The pump's predictor is built from contractions of the current numerical root. It is neither a precomputed exact trajectory nor an independently evolved covariance state. The ring's product metric and S120's counter metric are optional right preconditioners. The pump defaults to the identity metric. These choices are exposed so that their cost can be judged at matched global accuracy. A short solve can be useful even when its residual has not reached the requested tolerance; this is explicitly visible in the stage receipts and must be validated through the trajectory.

The source is contracted into the frame before constructing a full source MPO where supported. For S120, the exact direct contraction pairs a generator rail composed with left multiplication by $X$ with another copy of $X$. Its operator bond is $3\chi$; materializing $\mathcal L(X^2)$ would have bond $3\chi^2$. Both are algebraically identical before rounding. The materialized version remains available solely as an ablation. The pump and ring use the existing fused physical contractions.

For BS3(2), optional `reuse_endpoint_force=True` reuses the final-stage force as the next first stage when the accepted root and bond cap agree. A cap change invalidates reuse, while a rejected trial leaves the accepted cache intact. This removes repeated frame/source construction. Approximate solves depend on their warm seeds, so reused and freshly refined forces need not be bitwise identical; matched trajectory tests are retained for all three adapters. The compatibility default remains `False`.

After solving, remove the radial component of the force, decode it, and truncate to a work bond larger than the stored bond. This creates a finite-precision tangent step; the post-compression residual and contraction costs are model-specific receipts.

## Rank opening, integration and bond allocation

The pump and S120 start at the pure vacuum or polarized product at $t=0$. Their positive finite-channel/Gram opening is evaluated separately for a small positive time. The opening supplies the positive branch on newly occupied support; its compression error is included in acceptance. The uniform odd-ring initial state needs no such startup opening. The fixed generators in this study do not introduce later externally imposed rank-opening events. Handling a changed generator at a later event would require another explicit opening, not an extrapolation of this startup rule.

After coherent-model opening, integrate in $s=\sqrt t$, using $dX/ds=2sF(X)$. This regularizes the leading square-root startup. Use an embedded Bogacki–Shampine 3(2) pair with normalized, Hermitian compressed stages. An optional Heun/Euler pair provides a simpler comparison. In S120, the exact physical linear channel supplies Lawson transport and the force is split into its linear and nonlinear parts. Each stage contribution is transported over its actual physical time interval.

The high–low root distance estimates local integration error. A separate normalized raw-to-rounded distance estimates truncation error. Actual local ranks are selected by the tensor SVD; a monotone shared ceiling is increased by approximately 1.5 when needed. The default policy first resolves a failed temporal estimate, then grows the ceiling for excessive discarded weight. This avoids interpreting the temporary rank of an oversized trial step as a permanent representation requirement. At the maximum ceiling the controller retries a smaller step. No rejected proposal replaces the accepted root or previous force. A fixed-ceiling ablation can disable the discarded-weight acceptance gate while retaining time adaptation.

This is deliberately a simple allocation policy. It does not solve a global optimal distribution of rank across bonds, and the ceiling does not decrease. Local ranks can decrease during rounding. Per-stage compression budgets can overresolve a global target; the benchmark compares their overhead with fixed-ceiling evolution.

## Conditional positivity

An opening selects a positive branch before smooth evolution. Subsequent checks run when the root moves appreciably, the Krylov iteration encounters negative curvature, or eight accepted steps have elapsed. The ring probes physical odd configurations and overlap with its positive uniform state. The coherent models inspect normalized two-site partial traces of $X$. Negative probe values imply a sign violation; passing the probes does not establish global positivity.

A failing proposal is rejected and retried at a shorter step. If the already accepted input fails the same probe, the driver stops with an explicit reason: repeated halving cannot undo an earlier branch error. Positivity has its own threshold (`positivity_tol`), defaulting to ten times the local integration tolerance, so it is not accidentally tied to an arbitrarily tighter force residual. The threshold should be chosen with the desired global error in mind.

There is no persistent witness $H$, repeated polar retraction, or reference-based acceptance gate in this driver. Positive startup, inexpensive conditional probes and independently measured signed trajectory errors replace these expensive checks for the present experiments. Probe-disabled ablations test the cost of this choice; a small successful case does not establish that probes are dispensable in all models or sizes. In particular, probes can miss globally negative directions.

## What the accuracy target means

The local tolerance is **not** a promised global error. Each benchmark measures

$$E_{\mathrm{path}}=\max_{t\in\mathcal T_{\mathrm{accepted}}}\|X_{\mathrm{num}}(t)-\sqrt{\rho_{\mathrm{physical}}(t)}\|_F.$$

The positive reference is independent of the numerical root and never updates it. The sign of $X$ is retained. All accepted endpoints, including opening and specified transient checkpoints, are scored. The matched targets are $10^{-3}$ and $10^{-2}$ over a common horizon $T=8$, with selected longer continuations. No statement of continuous-time supremum control follows from this endpoint measurement.

The audit records passing completed paths, failures proven by a lower bound, unresolved bounds and time-limited prefixes separately. Reference construction and scoring time is reported separately from physical evolution. Spatial compression of exact reference roots is an offline diagnostic of representation cost, not an initialization or correction used by the solver. Fixed-bond polynomial contractions alone do not establish scalability at fixed global trajectory accuracy.
