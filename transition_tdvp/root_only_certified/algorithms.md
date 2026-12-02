# Evolving and certifying the stored operator root

An operator is vectorized by interleaving each physical index with its reference index. The real Frobenius inner product is $\mathrm{Re}\operatorname{Tr}(A^\dagger B)$. At accepted checkpoints $X=X^\dagger$ and $\operatorname{Tr}X^2=1$ to storage precision. The sole physical state is $X^2$. Computing a generator action, marginals or a finite-channel bridge may temporarily form this square. The optional factor $H$ is carried as a Hermitian approximation satisfying $HH^\dagger\simeq X$.

## Force prescriptions

Let $B$ be the real, isometric, gauge-fixed two-site variation frame on the occupied sector, $P=BB^*$, $\mathcal S_X Y=XY+YX$, and $R=\mathcal L(X^2)$. Method A (S-PCG) solves $\mathcal S_X F=R$ with the repository's ambient product preconditioner and uses $PF$. The stabilized projected method (S-II-P) solves $K v=B^*R$ for $K=B^*\mathcal S_X B$, and uses $Bv$. Each right hand side and preconditioner is evaluated at the current stage. The two exact solutions generally differ because the off-tangent part of the ambient solution can couple back through $\mathcal S_X$. On a common resolved and compatible range they coincide if the frame is complete or that coupling vanishes. Frozen exact controls use the same frame, support and $10^{-12}$ relative spectral cutoff.

For each one-site marginal of $X^2$, floor its eigenvalues at $10^{-12}$, raise to power $-1/4$ and divide by the largest local inverse weight. Tensoring the local operators gives $W$. Ambient PCG applies $Y\mapsto WYW$. Projected PCG applies $v\mapsto B^*(W(Bv)W)$. This is a residual preconditioner for a linear system. There is no ambient inverse in its projected initialization or in a projected matrix-vector product. An optional warm start reprojects the previous numerical velocity into the new frame. Identity CG, environment Jacobi and LSMR preserve the same reference variational equation if resolved to the same accuracy. The older Davidson force/witness implementation remains available for its original comparison. [Original normalization and product metric](../../scalable_cp_witness/code/mpo_cp_force.py) · [Frozen controls](stress.py)

At a positive root with lower bound $l$ on the enforced support, $K\succeq 2l I$ there. Accordingly $\|v-v_*\|_2\le\|B^*R-Kv\|_2/(2l)$ on a compatible range. The ambient equation uses the full RHS residual and the corresponding ambient gap. A small residual on the tangent space gives no bound on the orthogonal component of the physical defect. In the diagonal ring the action is pointwise multiplication by $2X$, represented as a TT contraction. Its native Galerkin solves use an explicitly charged coordinate frame. Recompute the original-equation residual after compression; on unresolved accuracy enlarge work cap or tighten the solver. Indefinite or incompatible stages use the existing range-aware fallback or reject. Remove the radial velocity $\langle X,F\rangle X$ before the midpoint update. The observed large-velocity stress also requires controlling the finite displacement $h\|F\|$.

## Rank, sign and support

If $Q$ projects onto a kernel and $Q\mathcal L(X^2)Q$ has positive newly occupied directions, the root increment typically scales as $\sqrt h$ there. A finite smooth Sylvester force cannot open that block. Apply the physical finite channel to the incoming numerical $X^2$, select the principal branch, compress, normalize and audit the stored result. For a candidate eigenvalue $s>0$ the witness preference for the positive sign is $4s\|H^\dagger u\|^2$ in squared fitting distance. A witness blind to $u$ ties. An event-local factor seeded at order $h^{1/4}$ can break the tie. The principal-root rule and the physical generator determine the opening even with no persistent factor. A positive root in the wrong symmetry sector passes a sign test, which is why occupied support remains a separate invariant. [Rank-opening analysis](../rank_opening.md)

The native odd ring starts in the uniform odd ensemble. A no-clock-event contribution lower-bounds every initially occupied population at finite time, so reachable rank stays fixed. Form the real frame with odd virtual parity, equal bra/ket bits and total bond counted across sectors. A contraction-based positive lower bound is checked after storage. In the vacuum fermion pump, a number-conserving sequence of nearest-neighbor Fock rotations constructs the analytic opening in the bright single-particle modes. The staggered dark mode remains empty until an explicit generator switch. A missing restricted dark frame or failed storage audit censors the step. In S120 the commuting channel includes both endpoint terms and a controlled inverse-square-root/root approximation. Stage conditioning in the coherent tensor experiments can itself require maintaining an auxiliary numerical operator and substantial work, even at zero persistent witness bond. [Native openings](coherent_opening.py) · [Coherent force and safeguards](coherent_force.py)

## Full and simplified controllers

~~~mermaid
flowchart TD
  A[Committed root, optional witness, time and ledgers] --> B{Reachable opening?}
  B -->|yes| C[Physical bridge from current root squared]
  B -->|no| D[Guarded midpoint Sylvester solves]
  C --> E[Store root with invariant support]
  D --> E
  E --> F{Stored sign sufficient?}
  F -->|yes| G[Full variant fits witness; minimal may skip]
  F -->|no| H[Absolute or factor repair; recheck sign, support and density]
  H --> G
  G --> I[Bound every accepted segment from stored endpoints]
  I --> J{All proposal budgets met?}
  J -->|yes| K[Commit numerical state and cumulative ledgers]
  J -->|no| L[Keep old checkpoint and retry within limits]
  L --> B
~~~

The validation controller uses the following sequence. Fixed-grid experiments record the bound offline, while strict runs execute the budget test online. A step-doubling trial keeps both accepted half-step endpoints; the discarded full-step alternative incurs work but contributes no interval to the committed path.

~~~text
initialize stored X, optional H, support and actual initial error C0
for each scheduled physical observation:
    copy incoming checkpoint and ledger
    if a reachable opening is indicated:
        propose the physical finite-channel root, seed an event witness if needed
    else:
        solve guarded velocity at X
        store midpoint of X + h F(X)/2 and check its range and sign
        solve guarded velocity there, store endpoint of X + h F(midpoint)
    apply the selected witness and post-storage checks
    choose one full interval or the two actual half intervals
    for each selected segment:
        construct physical defect from the two stored roots and generator
        add an upper bound to the trial ledger
        add terminal negativity or a proven sign bound
        compare with cumulative allocation epsilon * sqrt(t/T)
    on rejection keep the incoming checkpoint and all accepted ledgers
        tighten force/trace evaluation, refine h or raise permitted bonds
        stop at declared work, step or wall ceiling
    on success commit checkpoint and trial ledgers
score the recorded path independently after the numerical decisions
~~~

The baseline checks the opening at both stages, uses the repository's polar retraction, fits a persistent factor and conditionally repairs. The combined simplification uses Hermitian storage first, computes an absolute-value correction only when sign information calls for it, and skips the smooth factor fit when a current sign check suffices. Its dense sign audit costs an eigensystem; tensor runs substitute the proven model-specific sign check. The strict Hermite controller uses a single midpoint proposal, optionally subdivides the *same* polynomial for a tighter norm bound, then reduces $h$ or grows allowed bonds. The additional dense channel controller carries both a density and an unsigned-distance ledger. Root-only defect control can replace a duplicated trial integration on the certified cases. A density-only budget cannot resolve a signed branch ambiguity. [Controller](controller.py) · [Certificate and budgets](certificate.md) · [Local-channel telescope](local_telescope.md)
