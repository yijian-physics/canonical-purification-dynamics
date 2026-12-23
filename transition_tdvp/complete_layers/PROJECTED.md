# Projected midpoint implementation

[Adapter](projected.py) · [Tests](test_projected.py) · [Inherited solver](../study_b_prepared_siip/solver.py)

For a two-site Hermitian involution $F$ with two eigenvalues of each sign, let $H=X\otimes I$ on the **ordered** pair, including the closing pair $(N-1,0)$. Set $T=I+FH$. Since $TH=FT$ and $T^\dagger T$ commutes with $H$, the polar unitary $R$ of a nonsingular $T$ satisfies $RH=FR$. For small minimum singular value or a failed residual check the implementation aligns the positive and negative eigenspaces of the two local $4\times 4$ matrices. It checks the intertwining residual. Neither construction uses the current state.

For the supplied coherent jump, $FH=\cos\theta I + i\sin\theta\,Y\otimes X$, hence the polar factor is exactly $R=\exp(i\theta Y\otimes X/2)$. This is one jump, with interference between its two terms. The two-site channel is implemented by these three operations in order.

1. Apply $R^\dagger Y_{\rm in}R$ as a paired-leg unitary on the spatial MPO.
2. Call the original single-site projected midpoint solver for $X$ on the first site of the ordered pair with exposure $-\tfrac12\log(1-2p)$. For a single-site channel this is the sole operation, using its supplied involution.
3. Conjugate the new root by $R$ and restore the original layout.

These are internal coordinates for one physical update. The paired operator for conjugation by $R$ is $R\otimes R^*$ with indices permuted to adjacent physical/reference legs. Both basis changes use a $10^{-6}$ discarded-norm tolerance times the policy scale, per rotation. Each gate split and each routing SWAP receives an equal share of the squared budget. With $s$ swaps along the inbound route, each of the $1+2s$ cuts uses $10^{-6}\,\mathrm{scale}/\sqrt{1+2s}$. The outer timer includes basis construction, both gate applications, any SWAPs and truncations, and all attempts by the projected solver.

## Solver and counters

The unmodified spatial driver receives `Policy(orbit=False)` at unit scale. It seeds the next root by an MPO mixture and solves the projected residual equation iteratively. In the Hermitian root coordinates $Y$ the Jacobian of $Y^2$ is $\Delta\mapsto Y\Delta+\Delta Y$. Restriction to the spatial tangent basis $B$ gives the linear action $v\mapsto B^\dagger\{Y,Bv\}$. The finite-step relation $Z^2-Y^2=\{(Y+Z)/2,Z-Y\}$ underlies the midpoint endpoint iteration. The inherited settings allow two corrections, up to 17 Krylov iterations in the first, and incoming and retraction tolerances 0.0019 and 0.0007. The inherited internal tightening and bond policies stay active. Tile and sweep are contraction kernels of this same solver family. No dense full-state root, observer or parity formula enters the solver. For comparisons with a smaller policy scale, that factor also multiplies the inherited residual and local-check tolerances and changes the inherited adaptive cap rule.

- `iterations`, `matvecs` and `solves` count work across all attempts. `retries` counts repeated endpoint attempts. `rank_retries` reports internal retractions. `peak` includes input, solver working bonds and reported gate/routing bonds.
- `pre_tail` is the largest total relative squared Schmidt tail across attempted incoming compressions. `compression` is the largest normalized retraction displacement $d$ reported by the inherited solver. Its corresponding relative discarded weight is $d^2(1-d^2/4)$. `update_cut` and `force_cut` diagnose update compression separately.
- `rotate_discard` sums the discarded weights in the two basis changes. `discard` is the maximum of this sum, the incoming tail and the reported retraction weight. It is a peak diagnostic. The inherited routine does not expose a sum across all internal retractions. `movement` reports the largest incoming shift, internal compression shift or gate split displacement. The latter excludes any movement due to routing. Routing losses are reported separately as `swap_discard`. `normal` records the signed largest-magnitude pre-normalization rotation drift, zero if there is no rotation. Routing time is included within rotation time.

## Validation

Run `python3 -Bm transition_tdvp.complete_layers.test_projected` with one BLAS thread. The direct Kraus comparison uses seven random complex physical density matrices per involution. Maximum Frobenius discrepancies were $1.97\times10^{-16}$ or less for the matching jump, $9.56\times10^{-16}$ or less for a seeded independent complex balanced involution and $5.71\times10^{-16}$ or less for the antipodal case $F=-H$. The tests exercise the exponential identity and paired-index order. A mock exact inner action isolates routing errors on a random four-spin state. A separate six-spin comparison applies the actual projected solver, including the closing bond and the independent involution.
