# Predicting and remembering a signed amplitude

[Measurements](REPORT.md) · [Policy](solver.py) · [Response](response.py) · [Inherited controller](../adaptive_support_bond_lift/METHOD.md) · [Protocol](PLAN.md)

## Target and local fit

The numerical train represents a signed amplitude $Y$ on paired physical and reference sites. Its density is $YY^\dagger$. The target used for **grading** is the principal root of the physical reference. Two amplitudes can have identical density and different signed error. The online solver only sees its own train and each current channel.

Move the center to the channel. For a proper interval $R$, the exterior basis is orthonormal. Reshape its columns as local operators $B_\alpha$ and embed each Kraus operator within $R$. Write $A=\sum_\alpha B_\alpha B_\alpha^\dagger$, $C=\Phi_R(A)$. Near a product across the boundary, the first variation of squaring a Hermitian root $H$ is $D\mapsto HD+DH$. Applying the channel to the incoming variation and inverting that derivative at the output motivates

$$
\sqrt C\,T_\alpha+T_\alpha\sqrt C
=\Phi_R(\sqrt A\,B_\alpha+B_\alpha\sqrt A).
$$

Apply this complex-linear extension to every occupied column at the same fixed $A,C$. For $B_\alpha=c_\alpha\sqrt A$ with $\sum |c_\alpha|^2=1$, the right side is $2c_\alpha C$ and the supported solution is exactly $c_\alpha\sqrt C$. For the identity map it returns the incoming blocks on the supported entries. These statements assume exact support arithmetic. A strongly entangled exterior need not obey this product expansion.

Diagonalize each local marginal once for the response. Discard eigenvalues at or below $2\times10^{-14}$ times that marginal's largest. In the output eigenbasis divide the batched right sides by $s_i+s_j$, where $s_i$ are the retained square roots padded with zeros. Keep mixed support/null entries and set the null/null solution to zero. The discarded part is a possible bias. Log its residual, the discarded spectrum, the smallest retained root via the support condition number, and the norm at denominators below $10^{-5}s_{\max}$. The smallest positive denominator can be a single root when the support is deficient. The [offline sensitivity check](isolated/observer.py) also reports the denominator ratio. Kraus operators occur through sums defining the map, so unitary mixing of their labels leaves the prediction unchanged up to rounding.

Use a second local eigensolve to estimate a **single** marginal correction. For $M=\sum T_\alpha T_\alpha^\dagger$ solve

$$
MH+HM+10^{-7}H=C-M,\qquad D_\alpha=(HT_\alpha+T_\alpha H)/2.
$$

Add $D$ to the predicted blocks with a common factor $\min(1,0.03/\|D\|_F)$. This symmetric step respects the two sides of a Hermitian block. It is a heuristic and need not invert the full derivative of the block marginal. It vanishes in the product limit. No corrected block is installed in the state. The production weights for linear response and balancing are both one. The [offline ablation](linear_check.py) also isolates each change.

Use the new target only for $W=R$ and at most 262,144 complex block entries. For larger blocks and all halo proposals keep the published paired transport, overlapping contractions and weights. Collapse into the same numerical exterior frame as the active unfolding $X$. The existing compact polar fits $U$ minimizing $\|UX-T\|_F$ on the column space of $[X,T]$, extended by identity. This includes the original rank tolerance, tie regularizer and SVD retry. Reweighting columns alone cannot represent a component outside this space.

## What a density discrepancy loses

The published Revised controller transports a partial trace of a small physical density discrepancy through an overlapping channel. At first order it only sees $\sum_\alpha(D_\alpha B_\alpha^\dagger+B_\alpha D_\alpha^\dagger)$, and partial tracing can lose more. For example take the normalized two-qubit root

$$
Y(\theta)=(\cos\theta\,I\otimes I+\sin\theta\,Z\otimes Z)/2,\qquad 0<\theta<\pi/4 .
$$

The reduced physical state on the first qubit is constant $I/2$. The signed derivative has norm one. In the two exterior directions it is exactly a diagonal insertion with entries $-\tan\theta,\cot\theta$. The exterior Gram matrix changes with $\theta$, so a unitary on the first paired site alone cannot realize that motion. A shift of the active interval may make a previously external bond internal. This motivates keeping one virtual insertion. The [test](validation_test.py) checks the example. It does not imply that every missing direction is accessible.

## Causal correction

The sign of the saved error is **desired minus realized**. For the uncorrected gate $g$, write $z=gX$. Let $P$ be the old insertion contracted into the new block and acted on by $g$. Set $P=0$ when no filter survives. At a cold gate use just $g$. On an eligible overlap take the physical marginal of $z$ as $M$, use the mapped incoming physical marginal on $W$ as $C$, and use the same ridge equation to compute $E=\{H,z\}/2$.

1. Request $P+E$ clipped to norm .002. Fit a second compact polar from $z$ to $z+\mathrm{request}$. Skip requests below $10^{-9}$. Keep this correction only if it reduces the residual to that request and changes $z$ by at most .00201. Verify the composed gate on $X$. Apply **one effective unitary** with one normalized TT-SVD. The provisional fit is internal to this step.
2. After the split, let $B$ be the actual retained block. Form the residual $D=(T-z)+P+(z-B)=T+P-B$. The last term includes the realized correction and cut. The instantaneous tangent only guides the request. Adding it again would double count a proposed repair. The incoming error travels once through the provisional gate. Transport is first order and misses the action of the small corrective rotation on the prior.
3. On each eligible outer bond solve $\min_F\|BF-D\|_F^2+10^{-9}\|F\|_F^2$ in the corresponding unfolding, or its left analogue $FB$. Use only dimensions $1<r\le\min(32,2^w)$. Rescale to $\|BF\|_F\le.005$ or the left equivalent. Keep the single side with the smallest remainder if it improves on zero. Log saved norm, discarded norm, side, rank and bytes. The norm cap is on the inserted amplitude. This projection discards modes requiring two bonds or a larger rank.

Store at most one $r\times r$ complex matrix, bounded by $4^w$ entries as in the predecessor. Diagnostic logs do not serve as additional feedback. Require adjacent mixture steps, intersecting windows and age below three. Disjoint support, an intervening coherent gate or expired age starts a new history. If the link sits outside the current window including its boundaries, a QR center move crossed the link, or the rank differs, discard the filter. An eligible overlap can still use the instantaneous term. An explicit unitary gauge change transforms $F$ as $U^\dagger F U$ via `regauge`. The new gate acts on the entire block even for maps crossing a formerly retained boundary. The filter never expands a fitting query. Track the union of causal history separately from fresh queries.

## One step in pseudocode

```text
snapshot state, gauge, center, history and counters
center train on the current operation
for each permitted proposal, using the published order and escalation tests
    screen estimated local workspace
    predict columns in numerical exterior coordinates
    fit the unchanged compact polar and measure local discrepancies
    compare old and proposed actions on the new target before replacing the best
check the union of all realized queries, including rejected fits
if an eligible predecessor exists
    transport its valid filter, form the instantaneous tangent
    try a bounded corrective polar, keeping the original gate on rejection
apply one effective gate and split once
project predicted minus retained amplitude including the transported prior
record diagnostics, charged time and one accepted checkpoint
on failure restore the snapshot and retain the failed work record
```

The inherited ladder uses 4/4, 4/6, 6/6 or 6/8, meaning active width / context width, capped at $N-1$. At most four trials are allowed. The union of queried sites is at most $\min(8,N-1)$. The same soft tiers 32, 48, 64, 80, 128 and cutoff $2\times10^{-5}$ apply to new internal bonds. Inherited exterior bonds can exceed 128. The 1 GiB proposal estimate is a screen, separate from the 2048 MiB process watchdog. Gate construction, copying, center moves, rejected trials, correction, split and checks are charged. Exact CMI, model parameters, labels, future errors, optimal gates and reference roots never enter production. There is no phase adjustment, density projection or switch to S-II-P.

## Independent observers

For map support $S$, buffer $B=W\setminus S$ and exterior $E$, measure $L_W=I_\rho(S:E\mid B)-I_{\Phi(\rho)}(S:E\mid B)$ in nats. The compact optimal action for normalized exact unfoldings has $d_*^2=2-2\|Z_* X_*^\dagger\|_1\le L_W$. This one-sided test gives a sufficient local criterion at small loss. A large loss alone does not rule out a good gate. The fixed partitions define low ($\le10^{-4}$) and high ($\ge0.1$) bins. Attempted and selected windows are scored separately.

The common-gauge observer expands predicted columns back to the full exterior and retains the exact complement. It checks a polar with the true target offline. For $Q$ spanning the fitted columns, the error on exact input is split into in-span and orthogonal parts. The numerical-input error squared is the sum of squared training and target errors plus their signed cross term. Record normalized post-cut error and cut motion separately.

For each accepted gate define the offline error with **realized minus desired** sign,

$$
e_k=U_k X^*_{k-1}-X^*_k,\qquad
\Delta_k=U_k\Delta_{k-1}+e_k,\qquad\Delta_0=0 .
$$

Stream a second copy through the same gates with no cuts. Verify its difference from the split target and the identity

$$
\|\Delta_m\|_F^2=R_m^2+C_m,\quad R_m^2=\sum_k\|e_k\|_F^2,\quad
C_m=2\sum_k\operatorname{Re}\langle U_k\Delta_{k-1},e_k\rangle .
$$

The ten reproduced paths use the previous replay difference as the carried term. The new observer also propagates an independent vector recursion. The gap between the retained and replayed states isolates direct compression for the same gates. Refitting a second trajectory with the cutoff disabled measures the combined effect of changing the gates and the compression history. Its numerical discard floor is $10^{-13}$ in norm. The split reference versus the continuous root gives time splitting. These are vector differences whose norms need not add.

To test direction, compare the stored insertion at saving time with $X_k^*-Y_k$ using a real Frobenius cosine. Also report the cosine after removing the radial component from the estimate. For Revised, reconstruct a local tangent from the stored density difference for this diagnostic. The entering subset keeps non-negligible estimates above $10^{-9}$ whose bond becomes strictly internal at the next step. This measures alignment before transport, with selection by overlap. It cannot certify the future effect of a correction.
