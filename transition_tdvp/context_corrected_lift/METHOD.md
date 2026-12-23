# Fitting a signed purification in its incoming frame

[Final policy](feedback.py) · [Controller and fit](solver.py) · [Prediction](predict.py) · [Tested interface](solver_test.py) · [Results](REPORT.md)

## Three different errors

Let the physical map $\Phi_S(\rho)=\sum_a K_a\rho K_a^\dagger$ act on sites $S$ in $W=S\cup B$. The exterior is $E$. Kraus operators are extended by identities within each context. Let $\sigma=\Phi_S(\rho)$. The observer alone forms the exact principal roots and unfolds them on paired rows of $W$ as $X_*,Z_*$. For trace-one inputs the [single-gate criterion](../cmi_loss_lift/REPORT.md) is

$$
L_W= I_\rho(S:E\mid B)-I_\sigma(S:E\mid B),\qquad
d_*^2=\min_{U^\dagger U=I}\|UX_*-Z_*\|_F^2
=2-2\|Z_*X_*^\dagger\|_1\le L_W .
$$

The equality follows by maximizing the real part of the overlap using the polar factor. The loss is the full entropy gain minus the entropy gain on $W$, in nats. The inequality is sufficient at small loss. To exclude a single gate use the measured optimum, with numerical margins. The bound gives neither an estimator for $U$ nor a bound independent of path length. In particular a local gate applied to the wrong incoming state is a different problem.

The old fit trains on the unfolded principal roots of the *physical marginals* in $R$ before and after the map. For their joint column projector $P$ it implements the identity on $P^\perp$. Hence

$$
\|U_{\rm old}X_*-Z_*\|_F^2 =
\|P(U_{\rm old}X_*-Z_*)\|_F^2+
\|(I-P)(Z_*-X_*)\|_F^2 .
$$

The second term is missed displacement. The outside norm $\|(I-P)X_*\|_F$ alone says nothing about whether those directions need to move. For the new gate the observer uses this same old projector and measures both parts of its error independently. The identity-extension lower bound applies only to a gate with that extension.

## A target on occupied directions

Move the numerical tensor train's orthogonality center into $S$. Contract $W$ into a block with orthonormal left and right exterior bases. Group the paired physical and reference indices into rows, keeping both virtual legs in the columns. The resulting $X$ contains the Schmidt weights. $M=XX^\dagger$ is the reduced state on the **doubled** window, of dimension $4^w$. The physical marginal of $YY^\dagger$ has dimension $2^w$. Its square root is different again. An exterior basis change $X\mapsto XQ$ leaves $M$ invariant. In production, factored products with $X$ suffice.

A channel supplies the missing target. For an exact full positive root $Y=\sqrt{\rho}$, define $D_a=\sqrt{\rho}\,K_a^\dagger(\sqrt{\sigma})^+$, where $+$ is the support pseudoinverse. Then

$$
\sum_a K_a Y D_a
=\sigma(\sqrt{\sigma})^+=\sqrt{\sigma}.
$$

This identity suggests an approximation that uses bounded local coefficients. In a proper region $R$ containing $W$, reshape the actual paired block into matrices $B_\alpha$ indexed by the two exterior legs. Define

$$
A=\sum_\alpha B_\alpha B_\alpha^\dagger,\quad
C=\sum_a K_a A K_a^\dagger,\quad D_{a,R}=\sqrt A K_a^\dagger (\sqrt C)^+,
$$

$$
T_R(B_\alpha)=\tfrac12\sum_a
\left(K_aB_\alpha D_{a,R}+D_{a,R}^\dagger B_\alpha K_a^\dagger\right).
$$

The second prediction is the adjoint partner, so the linear action respects adjoints. It does not project the input to its Hermitian part. The replacement of the full coefficients by marginal ones is a numerical hypothesis. This is exact for a positive product across the patch boundary. Correlated exterior states can violate the approximation. We discard eigenvalues at or below $2\times10^{-14}$ times the local maximum when building these **coefficients only**. There is no spectrum or sign repair of the propagated root. Equivalent Kraus lists give the same prediction by isometry of their mixing matrix. The general interface accepts a Kraus list or recovers it from a small channel's Choi matrix.

Contract the predicted halo legs back with the exterior isometries outside $W$. This gives $\widehat T_R$ in the same frame as $X$. Projection drops a constant term from the local least-squares objective. Its norm is logged as `leak`. For the centered largest context $R_0$ use weight one. Include the allowable one-site trims containing $W$, and $W$ itself once. A smaller patch has weight

$$
\omega_R=\frac{.12^{|R_0|-|R|}}{1+\|\widehat T_R-\widehat T_{R_0}\|_F/.005}.
$$

Let $\bar T$ be their weighted mean. The minimizer of the weighted squared errors is a unitary completion of the polar factor of $\bar T X^\dagger$. This automatically weights input directions by their occupancy. If the prediction were a linear operation $H X$, the cross matrix would be $HM$. The largest context sets the basis for scoring disagreements. This weighting is heuristic. No observer decides which one to trust.

The implementation uses the [existing compact polar kernel](../../local_cp_large/procrustes.py). With more than 48 columns, take the thin SVD of $X$ and retain right singular directions above $10^{-11}$, then project both arguments onto them. Use a joint span with relative threshold $10^{-13}$, an identity bias of $10^{-12}$ inside it and identity outside. The span now contains the **occupied input and predicted output** up to these thresholds. The training residual measures disagreement with the projected mean. A small residual can still result from an incorrect prediction.

For fixed widths, the largest block has $\chi_L 4^r\chi_R$ entries. The marginal eigensolves cost $O(2^{3r})$ each, and the batched square products cost $O(\#K\,\chi_L\chi_R2^{3r})$. An unrestricted window polar would cost $O(4^{3w})$ plus the cross product. Compact projection reduces that cost at small local rank. Moving the center and importing the MPO also cost time outside this dense block calculation. These scalings are exponential in context width and can depend strongly on the exterior bonds.

## Bounded history

The first [freeze](PLAN.md) propagated only the previous density discrepancy. Its extra benefit was too small. The [revision](REVISION.md) uses both that discrepancy and the discrepancy of the provisional new gate. Only the correction routine changed. Let $z$ be the pre-cut provisional block and $\rho$ the actual physical input marginal on $W$. Write $b$ for the physical marginal after $z$, and $c=\Phi(\rho)$. Store one small Hermitian matrix $G$ from the last corrected checkpoint, equal to predicted minus realized post-cut density. No past physical state is replaced.

For a positive marginal $a$ and Hermitian discrepancy $g$ define $H_a(g)$ in the eigenbasis of $a$ by dividing $g_{ij}$ by $\max(0,\lambda_i+\lambda_j)+10^{-7}$. This is a damped local linear response for an infinitesimal filter. On an overlapping next window retain only $g=\mathrm{Tr}_{W_{\rm old}\setminus W}G$. Compute $H$ on the overlap using the corresponding reduction of $\rho$, then embed it in $W$. Carry the resulting discrepancy forward by the full supplied channel

$$
J=\Phi(H\rho+\rho H),\qquad F=H_b(J+c-b).
$$

Information on sites leaving the window is discarded. New sites enter through the numerical marginal. A channel crossing the previous boundary is applied to the whole current window after this extension. An intervening coherent gate, disjoint windows or three previous overlap links trigger a reset. No unsupported boundary map is silently skipped. This is a first-order estimate of the effect of composing the maps, with a short lifetime. It avoids building a joint density over all visited windows.

For each exterior column in matrix form use the signed tangent $(Fz_\alpha+z_\alpha F)/2$, multiply by 1.6 and clip the total request to .002 in Frobenius norm. Fit a second compact unitary from $z$ to the requested signed amplitude. This constrains the correction relative to the provisional sign. It cannot recover an unknown wrong sign from density data. There is no assumption of a near-identity operator on arbitrarily unoccupied directions. The bound is on the action on the numerical state.

Skip requests smaller than $10^{-9}$. Accept only a verified unitary reducing the signed target distance and moving $z$ by at most .00201. On rejection retain the original gate. No retry. Compose the two local unitaries in their joint QR basis, verify again, and compress once. In either case record the new $G=c+J-b_{\rm post}$. Cold and reset operations use $J=0$ and no corrective fit. The earlier version omitted $c-b$ from $F$ and used unit gain. The instantaneous control removes $J$ while preserving the same eligibility schedule.

```text
advance(current tensors, map, geometry, memory)
    if coherent, apply paired conjugation and break the correction chain
    center on the support and build the incoming block
    for every allowed context inside the charged union
        form its marginal coefficients and transport the actual block
        contract the halo back into the common exterior frame
    fit and verify the occupancy-weighted gate
    if history enabled and a consecutive overlap survives
        carry the old signed density discrepancy through the current map
        fit one small signed displacement and accept or roll back locally
    apply the verified product once and split with the common cutoff and cap
    log all proposals and append the physical checkpoint
    retain one discrepancy on the current active interval
```

Only this final memory matrix, its support, age, link position and reach enter the next correction. Prior query and cost records are append-only diagnostic output. A new context uses at most six sites. The cumulative spatial span of an unbroken history reached seven. The memory tensor used at most 4 KiB. [Step logs](trajectory/revision/data/) include resets, retained bytes, correction time, request, actual movement, residual, decision and cumulative reach.

## Independent polar and invariance checks

For $\Phi=(1-q)\mathcal I+q\,\mathrm{Ad}_F$ and orthogonal physical branches of an exact positive root, the true paired target is $C X$ with $C=\sqrt{1-q}\,I+\sqrt q\,D$ and $D$ doubled conjugation by $F$. This follows by squaring the positive sum on orthogonal supports. The [independent check](polar.py) forms $M$ explicitly and uses a full SVD of $CM$ with a unitary completion. On the low and high 5+5 joins, $\|\rho F\rho F^\dagger\|_F$ vanishes, formula error is below $3\times10^{-22}$, and the unshifted polar reaches the four-site optima .01031% and 33.7401%. The formula alone is not an isometry on every occupied subspace. Adding $10^{-14},10^{-12},10^{-10}$ times the identity changed its action by at most $4.78\times10^{-6}$ on these two inputs.

The [full sweep](polar.json) includes small branch leakage and a sign test. A negative eigenvalue of −.04 leaves the density unchanged and the scalar branch overlap exactly zero, yet the formula, its polar and the general method all err by 8%. On seven interacting sites at $V=.25,\tau=.2,p=.5$, the branches overlap by .471. The orthogonal formula's polar errs by 9.94% and the general fit by .211%. No production path uses the orthogonal rule.

Virtual rotations at equal Schmidt weight left $M$ and the pre-cut action invariant to below $10^{-14}$. On the interacting half mixture, bounded nonunitary gauge changes altered $M$ by $1.70\times10^{-15}$ and the pre-cut action by $4.08\times10^{-11}$ or less. The post-cut states differed by $1.12\times10^{-5}$, within the two measured cut displacements of $1.57\times10^{-5}$ each. The test checks the triangle bound separately. It does not require the SVD to select identical truncated vectors in nearly degenerate spaces.
