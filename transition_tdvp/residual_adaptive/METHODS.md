# Algorithms and interpretation

## Experiment and budgets

Start from the same physical principal root prepared at $t=\ln 2$. [The original schedule](../adaptive_bond_scaling/design.py) applies the three-site description of $F=X\otimes I\otimes X$ at anchors $0,2,\ldots,N-3$ in ascending order. A bath maps $\rho$ to $(1-p)\rho+pF\rho F^\dagger$. The moving kick acts by conjugation with the supplied three-site matrix, including when $V=0$. Integer event $i$ counts both types of operations. Bath index $k$ does not advance at kicks. Index $-1$ records the input and 0 records its conversion. In the uniform test, $i=5\ell$ is a kick for $\ell=1,\ldots,74$. The final bath is $k=300$ at event 374.

The pre-run [plan](data/plan.json) fixes the input and ordered schedule hashes, engine hash, candidate set, repetition and scoring rules. Check the [streaming plan](data/streaming_plan.json) for the larger jobs. The solver APIs take physical data, numerical options and a remaining event budget. Schedule names and coupling select inputs only in the experiment harness. Small-system observer decompositions appear only in scoring. Neither solver reads observer data. The changed-preparation transfer experiment uses a full-rank mixed product, reorders the bath anchors and inserts a different noncommuting parity-breaking gate at odd anchors.

Both methods use the same dispatch. When a complex128 physical matrix fits the 8 MiB per-matrix threshold, use the two-block implementation below. Above that threshold use the reviewed spatial worker and inherited settings. The lift uses `tail1500`. S-II-P uses `short` for maximum bath probability below 0.04 and `published` otherwise. The inherited kick tolerance is 0.001. The two-block algorithms use the same tighter event budgets for both methods. All primary nine-spin jobs and fresh 75-sweep baselines have 1,200 wall seconds and 2,050 MiB RSS per job, with resource checks at event boundaries. Parallel trials have one BLAS thread per process. Compare CPU as well as wall time because concurrent load varies.

**Scope of the improvement.** The new implementation consumes exponential local workspace. For $d=2^N$ it uses several $O(d^2)$ arrays and cubic spectral work. The stored purification is an MPO on two grouped sites, with one adaptive internal bond. Its bond is the physical center cut. The reported center bond and bytes refer to emitted states. The additional `peak_attempt_chi` and `peak_attempt_bytes` fields include intermediate and rejected proposals. The inherited implementation stores an MPO on individual sites, for which we plot the largest cut. Equal displayed bonds need not mean equal memory. All $N\ge11$ trajectories in this study use the unmodified streaming fallback. The fully blocked nine-spin cost and accuracy must not be extrapolated to longer chains.

## Carried defect and compression

The local physical symbol is the row and column pair of the spin operator $Y$. In this convention the density is $Q(Y)=YY^\dagger$ and a kick sends $Y\mapsto UYU^\dagger$. The paired-site change of basis uses the four Hilbert-Schmidt normalized Pauli matrices, so Hermitian operators have real coordinates. At the center cut the algorithm chooses the smallest positive rank with discarded sum of squared singular values at most $\epsilon^2$. It rescales the retained state to norm one **inside the algorithm**, then measures the actual displacement. Scoring uses the returned state unchanged.

Let $E$ be the number of original events and let $\tau=0.01$. Define

$$
t_i=\tau/\max(9,2+\sqrt{\max(1,E-i)}).
$$

The bath and conversion thresholds are $0.12t_i$, the coherent threshold is $0.16t_i$ and the unitary fit threshold is $0.36t_i$. A finer proposal halves $t_i$. These are empirical local allocations. They do not bound the accumulated root error.

Maintain a signed Hermitian matrix $D$, initialized with the density discrepancy of conversion. With $Y$ the accepted input and $Z$ the next returned root, form

$$
G=Q(Y)+[\Phi(Q(Y))-Q(Y)]+\Phi(D),\qquad
D'=\Phi(D)+[\Phi(Q(Y))-Q(Z)].
$$

Each row of $D'$ uses one real scale and signed 16-bit real and imaginary mantissas. Symmetrize after unpacking. This costs $4d^2+8d$ bytes of persistent storage and full matrix operations during the proposal. Record the norm of every rounding error, including both accepted half steps and discarded proposals separately. At exact arithmetic the recurrence would preserve $Q(Y)+D=\rho$ by induction. The measured defect is consequently a high-information global estimator. Its cost belongs to the algorithm. No principal root of $G$ is computed. In the memoryless control the carried term is removed on every call, including during the update.

A bath with $\|G-Q(Y)\|_F<0.046t_i$ can return the identity unitary or zero tangent, updating the defect only. Each such event still produces a scored state. This is especially important on the original weak five-sweep task, where a pass alone is weak evidence for resolving dissipation. A kick always conjugates the actual root and propagates the defect, with no intervening bath fit.

## Two ways to act on a residual

At trial root $X$ diagonalize **the current iterate** $X=V\,\mathrm{diag}(s)V^\dagger$, form $h=V^\dagger(G-XX^\dagger)V$ and use
$a_i=\max(|s_i|,0.52\sqrt{\max(0,\Re h_{ii})},0.0004)$.
These diagnostics use only the current trial and the supplied physical map. The floor and one-sided diagonal increment $-\min(s_i,0)$ stabilize weak modes. Both algorithms include this increment before bounding the direction norm by 0.65. Negative eigenvalues after compression can remain. No post hoc branch repair is used in grading.

### Lift

Use a preconditioned least-squares predictor with coefficients

$$
H_{ij}=\frac{h_{ij}(a_i+a_j)}{2(a_i^2+a_j^2+(0.05t)^2)}.
$$

The numerator follows the adjoint of the density differential. The denominator bounds the squared sum of the two regularized eigenvalues. Normalize the proposed Hermitian $T=X+VHV^\dagger$ after the safeguards. **Only a fitted doubled-space unitary can change the bath state.** Unfold the real Pauli coordinates of $X,T$ as matrices $A,B$ with support rows and exterior columns. Use widths 3, 6, 7, 8 and the available ceiling, sorted and deduplicated, centered on the supplied operation and clamped to the chain. Stop at tolerance or keep the best fit. For the compact fit write

$$
[A\ B]=Q[C\ D_T],\quad U=\operatorname{polar}(D_TC^T+10^{-14}I),\quad
A'=A+Q(U-I)Q^TA.
$$

If there are fewer support rows than twice the number of exterior columns use $Q=I$. Otherwise a thin QR builds the needed subspace. The operator is orthogonal on the span and identity on its complement. Complex-linear extension is a unitary on the doubled window. The small polar matrix is at most $\min(4^w,2\cdot4^{N-w})$ across, with the basis itself still costed. A full-chain update can have a two-dimensional polar factor and still require a full physical state. A small factor does not imply locality.

Each accepted fit counts as one layer. Within an original event the widest accepted window is reported, and the scores include CMI at every accepted window on that original map. For composed prefixes, the event table also gives the maximum cumulative loss across these windows in `actual_cumulative`. For each window separately it sums the original losses from the group anchor through the present output on that same partition. If no bath gate acts there is no support loss to report. Diagnostic [factorized circuits](CIRCUIT.md) vary depth, gate arity and purification bond independently and include oracle targets. They never enter the timed solver.

### Projected S-II-P

For Hermitian increments $\Delta$, $Q(X+\Delta)-Q(X)=\{X+\Delta/2,\Delta\}$. Solve the finite-step residual by projected relinearization. At each iterate the Jacobian on the symmetrized eigenvector pairs has eigenvalues $s_i+s_j$. Use a regularized response

$$
J_{ij}=h_{ij}/\max(a_i+a_j,0.05t).
$$

Keep off-diagonal entries strictly above both the median-order cutoff in $|J|$ and $0.2t/d$. The mask also zeros small diagonal responses before adding the one-sided stabilization in the reserved diagonal directions. Form the Hermitian part after back transformation. This is a time-dependent Galerkin space for the root differential, with regularized denominators. It can include nearly half of the full real dimension. The masked step, trust radius, normalization and two-block retraction define the update. Recompute the space after each accepted iteration. This is a regularized finite-step iteration based on the midpoint identity. Each linear solve uses the current iterate's Jacobian, without explicitly diagonalizing a midpoint. It is different from running the original spatial Krylov solver with a larger bond. No unrestricted Sylvester correction or density square root follows the projection.

### Acceptance and scheduling

Try up to nine corrections. Roll back a proposal if it increases the density residual by more than one part in $10^5$. Stop when the proposed direction is small, the density residual is small, or the fit stalls. A rejection with defect above $0.15t$, a nine-iteration limit with defect above $0.2t$, or an initially large direction above 0.2 requiring more than two iterations can trigger a two-half-step trial. Compare the full and refined roots and select refinement only if its defect is below 95% of the coarse one. There is one rollback level. The probability $p/(1+\sqrt{1-2p})$ is used only for the verified involution and when strictly smaller. There is no refinement at $p=0.5$.

The scheduler checks identical consecutive bath operations, support, unitarity and involution. Composition uses $q+p-2pq$. No composition crosses a kick. The merged benchmark uses $P=0.000125$ and the split benchmark uses $p_s=(1-(1-2P)^{1/16})/2$ from the original design. The raw path advances from every emitted state. The grouped path checkpoints the group input and solves each successive prefix from that same input, with no future parameters in the prefix. Only the last such output advances the group. The `end` path evaluates just the last prefix and is ineligible for a full pass. The `group` ablation limits prefix work to one iteration without retries. The `full` path combines cumulative prefixes and adaptive work. Both grouping and reconstructing the intermediate states are timed.

```text
convert the input, compute and pack its density discrepancy
partition the schedule into compatible groups
for each group
    retain the accepted group input as anchor
    for each required causal prefix
        construct the cumulative operation on the anchor
        propagate the defect and build the density residual
        conjugate on a kick, otherwise propose a fit or projected step
        accept decreasing iterations, compress, update the defect
        if refinement is warranted and available
            recompute two half steps from the anchor and compare
        emit the selected state and record all attempts
    advance from the last output
```

## Independent evaluation

The solver trace is closed before scoring. Temporary checkpoints are hashed. Each independent grade includes all spin sectors without rescaling, optimizing ancillas or aligning signs. For raw error $e$ the interval is $[\max(0,e-\delta-g),e+\delta+g]$, with the observer allowance $\delta$ and inherited guard $g=2\times10^{-6}$. The strict upper bound must be below 0.01 at input, conversion and every original output. A lower bound at least 0.01 is a confirmed miss. A straddling interval is uncertain. Resource and numerical stops remain separate even after a miss. All post-miss values are diagnostic. Scores and ratios use simultaneous events. A ratio is omitted when the denominator is within ten omission radii of zero.

At checkpoints the independent observer compares the packed estimator to $\rho-Q(Y)$, including its projection onto target-root eigenvalues below $10^{-4}$. This projection includes the null space. Sign sensitivity still requires the full signed distance. At every event on the nine-spin paths compare the vector of site magnetizations from $YY^\dagger$ to both the full and kick-only control. See [observer checks](OBSERVER.md) for CMI partitions, signed kick changes, uncertainty and the independent physical validation at larger sizes.

CPU and wall clocks include conversion, constructing groups, each update, its observers, rank selection, retries and retractions. Spin preparation, loading inputs, writing and hashing validation snapshots and offline grading are outside these clocks. Peak process RSS can include checkpoint I/O overhead. The old solver receives the same physical tensors and ordered map descriptions. Its 0.001 kick budget is intentionally retained to measure the price of the new representation and accuracy. [Baseline drift and replay](OLD.md) separates the earlier prediction, solve or fit, truncation and kick errors.
