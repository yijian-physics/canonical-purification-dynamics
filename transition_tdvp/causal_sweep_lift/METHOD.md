# A local unitary lift with signed corrections

[Results](REPORT.md) · [Implementation](solver.py) · [Context choice](cold.py) · [Moment contractions](moments.py) · [Earlier response derivation](../predictor_drift_lift/METHOD.md)

## Which error is being controlled?

Let $Y$ denote a normalized amplitude on paired physical and reference sites. The desired amplitude is $Z=\sqrt{\rho}$ in a fixed physical basis. The grade is $\|Y-Z\|_F$, with no sign, phase or reference gauge optimization. Fitting the density $YY^\dagger$ alone leaves a right-unitary ambiguity.

For a proper contiguous interval $W$ of width $w$, put the center of the paired train inside $W$. The block $X$ has $4^w$ rows and one column per pair of exterior bond indices. Orthogonality of the exterior bases makes the block norm the global Frobenius norm. Given a local estimate $T$, the controller fits a paired gate by

$$
\min_{H^\dagger H=I}\|HX-T\|_F^2
=\|X\|_F^2+\|T\|_F^2-2\|TX^\dagger\|_* .
$$

The polar fit acts on the span of both blocks. It is the identity on the orthogonal complement. Applying $H$ leaves the exterior Gram matrix $X^\dagger X$ unchanged. In particular, some desired shifts cannot be realized on this support. At a full-column-rank optimum $HX$, the normal residual has the form $(HX)S$ with Hermitian $S$. This follows by orthogonality to all skew-Hermitian left variations. A filter on one boundary approximates this residual cheaply. A later window can bring that boundary into its interior.

## Choosing context on an independent exposure

The notation $w/r$ gives the active width and the width queried for fitting. Both are clipped at $N-1$. The [previous selector](../adaptive_support_bond_lift/solver.py) begins with 4/4 or 6/6 based on exterior column counts and can widen using the fitted residual, marginal mismatch, mass deficit and halo diagnostics. The [revised rule](cold.py) makes three changes.

1. After a 6/6 proposal on a chain with room for more, request 6/8 also when $\sqrt{2|1-\|T\|_F|}>0.003$. Losing a small perpendicular component can decrease a norm only quadratically. The square root converts that diagnostic to an amplitude scale. It provides no error certificate.
2. If a 4/4 fit asks for 4/6 and has at least 128 exterior columns, try 6/6 directly when the neighboring six-site proposals fit the workspace.
3. At 6/6 with more than 64 exterior columns, skip the extra 6/8 fit. Retain the workspace checks on every proposal.

Rejected reads count toward the width, elapsed time and workspace checks. There are at most four proposals. An empty-history channel uses this frozen selector. A later channel also falls back to it if the active window would exceed four exterior columns or the warm workspace allowance. The fallback drops the old insertion and invalidates the moment cache.

## Updating the target on overlapping intervals

A warm channel uses $w=\min(6,N-1)$ when eligible. Reconstruct one pending insertion $P$ inside this block, if valid. Put $B=X+P$ and view its columns as physical operators $B_i$. The gate still acts on $X$. The [supported linear response](../predictor_drift_lift/response.py) with unit response weight and one damped marginal balance gives $T_0$. For the correction, write the amplitude in an orthonormal exterior operator basis $F_i$. Then

$$
G_{aij}=\operatorname{Tr}(F_a^\dagger F_i F_j^\dagger),\qquad
D_a(B)=\sum_{ij}G_{aij} B_i B_j^\dagger .
$$

These are exactly the coefficients of $BB^\dagger$ projected onto the occupied exterior space. A physical channel $\Phi$ inside $W$ commutes with this projection. The residual is $R_a(T)=\Phi(D_a(B))-D_a(T)$. Missing exterior products and the right-unitary ambiguity limit what this equation can determine.

The solver builds $G$ from isometries **already emitted** by previous local splits or center moves inside earlier windows. At a chain end it starts with a single-site contraction. A compatible next isometry can extend the contraction. Two edges combine by a tensor product with matched index order. Each record carries a side, cut and original timestamp. Only matching cuts and ranks within 16 factors are usable. Each side has at most $4^3$ complex entries. If either needed edge is absent, or the exterior is scalar, the solver uses $T_0$ directly.

For a usable moment, diagonalize $M=\sum_i T_{0,i}T_{0,i}^\dagger=U\,\mathrm{diag}(s^2)U^\dagger$ locally. With $T_{-1}=T_0$, apply up to eight updates independently to each residual component, coupled through $D$,

$$
T_{k+1,a}=T_{k,a}+
0.85\,U\left[\frac{(U^\dagger R_a(T_k)U)_{ij}}{s_i+s_j+\max(0.002\max s,10^{-13})}\right]_{ij}U^\dagger
+0.38(T_{k,a}-T_{k-1,a}).
$$

The denominator approximates a Sylvester inverse on the local marginal. This is an iterative heuristic. Keep the smallest projected residual including the initial estimate, stop below $10^{-12}$ or above ten times the best norm, and reject nonfinite residuals. The iteration never substitutes a reference root into the train.

## Carrying one residual and steering at a coherent factor

Apply the compact fit to the live $X$, then perform one normalized TT-SVD. Let $B'$ be the realized block. Store a fit to $E=T-B'$. This includes the incoming correction once and also captures the compression displacement. For each eligible boundary with rank $1<r\leq\min(32,2^w)$, unfold $B',E$ as matrices $A,D$ with that link on the right, taking adjoints on the left boundary. Solve

$$
F=(A^\dagger A+10^{-9}I)^{-1}A^\dagger D .
$$

Cap $\|AF\|_F$ at .005 and keep the one side yielding the smallest residual below $\|E\|_F$. Discard invalid rank, chart, support, scale and age matches. A QR center crossing that would change the saved chart clears the insertion. Explicit unitary regauging conjugates it and transforms the moments. The minimum accepted norm is $10^{-7}$. The maximum chain of handoffs is eight operations, up from three.

At a coherent conjugation $g$, seek a proper interval containing its support and the saved link strictly inside. With a valid prior and sufficient workspace, fit $hX\simeq X+P$. Use the composite $gh$ only if the estimated distance to $g(X+P)$ does not increase beyond rounding tolerance. Apply it as a **single paired unitary followed by one split**. The extra steering changes the action on an exact input, so the observer includes that error. On failure apply $g$ alone and reset the prior. The protocol keeps every physical checkpoint.

```text
for each supplied local operation
    if a cold or oversized channel
        use adaptive context, fit a compact gate and commit
    else if a warm channel
        gather X and any valid prior P, form the local response at X + P
        if a compatible moment exists, refine the target with projected residuals
        fit H from X to the resulting T
    else if coherent steering is admissible and passes its local check
        H = g h, T = g(X + P)
    else
        apply g alone and clear the insertion
    for a corrected fit, split H X once and retain one boundary fit to T - B'
    update or invalidate eligible edge records and record the work
```

The warm split cutoff is $10^{-9}$ at the same new-bond cap 128. A separate control restores the prior tiers. On a warm channel with $m\leq4$ exterior columns and $d=2^w$, the block has $md^2$ entries. The local eigensolve costs order $d^3$. Pair products cost order $m^2d^3$ per update with order $m^2d^2$ intermediate storage. These are exponential in width. The small causal payload excludes the paired train, diagnostic history, scratch and rollback copies. A proper spatial query does not imply a proper subspace of information. For $N=7,w=6,m=4$ the occupied coordinates span all $4^7$ entries.

## Detecting coherent accumulation

The observer saves the actual gates chosen on the evolving compressed trajectory. Replay those gates without splits, starting at the exact initial amplitude. For the exact split root $Z_j$ define $\delta_j=H_j Z_{j-1}-Z_j$ and the replay error $e_j=H_j e_{j-1}+\delta_j$. Unitarity gives

$$
\|e_k\|_F^2 =
\underbrace{\sum_{j\le k}\|\delta_j\|_F^2}_{R^2}
+\underbrace{2\sum_{j\le k}\operatorname{Re}\langle H_j e_{j-1},\delta_j\rangle}_{C}.
$$

Positive $C$ indicates reinforcement. Negative $C$ indicates cancellation. The root-sum-square $R$ can grow while the replay error falls. This fixed-gate replay isolates direct displacement from cuts. It cannot remove their influence on later gate choices. Comparing the exact split root to the continuous reference at full steps measures time discretization independently. All three diagnostics run outside the policy.
