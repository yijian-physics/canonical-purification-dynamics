# Measuring the cost of complete dissipative layers

[Results](REPORT.md) · [Reproduction](REPRODUCE.md) · [Frozen settings](data/plan.json) · [Physical checks](REFERENCE.md)

## One ordered channel stream

On the periodic ring define $P=\prod_j Z_j$ and

$$
K=-0.35\sum_j Z_j-J\sum_j(X_jX_{j+1}+0.2X_jX_{j+2}),
\qquad \rho_0=\frac{(I+\eta P)e^{-K}}{\mathrm{Tr}[(I+\eta P)e^{-K}]}.
$$

Both interactions flip two spins, so $[K,P]=0$. We checked this numerically. $J$ affects preparation only. Each solver receives the same normalized MPO of the **positive** root, with physical and reference indices paired and site zero first. For 8, 10 and 12 sites, [preparation](prep.py) splits the exact root by sequential SVD with a total $10^{-5}$ norm budget. The larger inputs use a converged imaginary-time MPO and $(aI+bP)$ with $a,b=(\sqrt{1+\eta}\pm\sqrt{1-\eta})/2$. See [large-ring convergence](LARGE.md) for the separate normalization test and estimated errors. The two solvers share each input hash. Symmetry formulas and state labels stay outside the update routines.

In either bath one map sends $\rho$ to $(1-p)\rho+pF\rho F^\dagger$, $p=1/4$. In A, $F=X_j$ and each layer takes $N$ maps in increasing order. In B, $F=\cos(\pi/12)X_j I_{j+1}+\sin(\pi/12)Z_j X_{j+1}$. Its two amplitudes interfere in **one** Kraus operator. Layer 1 uses even anchors, layer 2 uses odd anchors, and so on, always increasing, with $(N-1,0)$ last in every even layer. Each matching contributes $N/2$ maps. Neither method groups maps, subdivides the bath, resets the input or queries the physical reference. The same trajectory supplies all four depths.

## Local unitary lift

A purification is a vector of paired local dimension four. A gate on the doubled window may act on **both** physical and reference spins. Let $A$ denote the channel support. Add one unacted spin on each side of $W$ to obtain its context $R$. All windows follow ring order.

| Policy | Single-site bath | Pair bath | Left and right buffer for B |
|---|---|---|---|
| L | $W=3,R=5$ | $W=4,R=6$ | 1, 1 |
| W | $W=5,R=7$ | $W=5,R=7$ | 2, 1 |
| R | — | $W=5,R=7$ at 8 and 10 | 1, 2 |

Here W and R in the policy column are fixed run codes. Neither uses event-by-event placement selection. A uses symmetric support. The [predictor](lift.py) and [spatial update](spatial.py) implement the following steps.

```text
for each physical map in the given order
    form rho_R by tracing the current Y Y† outside R
    a = positive_root(rho_R)
    b = positive_root((1-p) rho_R + p F_R rho_R F_R†)
    unfold a, b to M_a, M_b with doubled W on rows
    Q [A0 B0] = thin_QR([M_a M_b])
    V = polar(B0 A0† + 1e-12 I)
    check Q†Q and V†V against identity
    bring W together by paired-site swaps if needed
    apply I + Q (V-I) Q† to the actual purification on W
    split by SVD, normalize and undo the route
    use that output as the next Y
```

The fit minimizes the local squared distance with a small bias towards identity. Outside the joint column span the regularized polar is identity. Each unfolded matrix has only 16 columns. The marginal contracts a double layer or [bounded panels](contract.py) depending on geometry and tensor sizes. Only the context roots require eigendecomposition. Prediction is local in physical support, although contracting the environment can involve every MPO tensor.

The spatial order stays $0,\ldots,N-1$ between maps. For a wrapping gate the shorter end moves by adjacent swaps. A permutation places the gate legs in channel order. With $s$ inbound swaps and width $w$, each split receives squared budget $(7\times10^{-4})^2/(w-1+2s)$. Mixed-canonical QR sweeps make the squared singular-value tail a state-space weight. Keep the smallest nonzero rank meeting its share. The discarded weights add for accounting. The sum of step displacements bounds the norm change from the whole route, which can exceed the square root of the summed weights. At 8 and 10 the observer additionally applies the recorded compact gate directly to the actual incoming coordinates and measures the full displacement from that uncompressed output.

## Projected evolution

[Spatial S-II-P](PROJECTED.md) uses the inherited [expose routine](../study_b_prepared_siip/solver.py) with `Policy(orbit=False)` and exposure $-\log(1-2p)/2$. For the next Hermitian root $Z$ and $M=(Y+Z)/2$, $Z^2-Y^2=\{M,Z-Y\}$. In tangent coordinates the correction solves a projected Sylvester system with action $v\mapsto B^\dagger\{M,Bv\}$. The same projected midpoint algorithm, tolerances and internal retries apply to every size.

The [adapter](projected.py) intertwines the given balanced two-spin involution with $X\otimes I$. It conjugates the input into that basis, makes one exposure, then undoes the conjugation. For this particular jump the rotation is $\exp(i\theta Y_jX_{j+1}/2)$ with Pauli $Y_j$. Both rotations cost time, including seam routing and a $10^{-6}$ norm budget per rotation. The checks include an unrelated complex involution, a singular intertwiner, random direct Kraus comparisons and an ordered seam update.

## Independent grading and interpretation

The [observer](REFERENCE.md) applies each original Kraus map to the density and obtains its principal root. For $B=W\setminus A$ and $C=W^c$ the two marginals on $B$ and $BC$ are invariant, giving

$$
L_W=I_{\rm before}(A:C|B)-I_{\rm after}(A:C|B)
   =\Delta S_{\rm global}-\Delta S_W
$$

in nats with post-minus-pre entropy changes. Primary windows have two buffer spins on each side, widths 5 for A and 6 for B. We also measure widths 3 through 6, placing any surplus on the left, and width 5 with the surplus on the right. A loss at most $10^{-4}$ is small, at least $0.1$ large. Counts use moving partitions. Summing these losses would not give a single net CMI change.

Small loss probes a **single physical step**. For an actual unitary $U_m$ and reference roots $Y_m^*$, the triangle inequality gives
$e_m\le e_{m-1}+\|U_mY_{m-1}^*-Y_m^*\|_F+\delta_m$
with $\delta_m$ the displacement from implementing that gate. Neither a small loss nor an optimal one-step fit controls accumulation by itself. The [polar probes](OPTIMA.md) minimize the single-map error over *all* doubled unitaries on each proper window. Comparing that lower bound with exact-input fits and then with connected paths isolates support, prediction and accumulated error. Distance differences need not add.

[Scoring](score.py) starts after the trial closes. We compare every signed coordinate with no alignment, including the supplied input and its solver copy. Report $e_m=\|Y_m-Y_m^*\|_F$ and add the per-target empirical radius plus $2\times10^{-6}$. Every upper value through the depth must be strictly below 0.01. A lower value at or above 0.01 proves a numerical miss within that error model. An interval touching the threshold from below remains uncertain. A stopped run retains its first known miss. An incomplete target series can prove an early miss, but cannot certify a later pass. Parity, $Z_0$ and omitting the bath are controls only.

## Timing protocol

The [plan](data/plan.json) freezes code hashes, schedules, prepared inputs and limits before timed trajectories. Costs include setup after loading the common tensors, routing, rotations, all attempts, compression and online checks. Import, input file I/O, snapshot writes and offline grading are excluded. Process CPU and elapsed seconds are both recorded with one BLAS thread. RSS is the process high-water mark in MiB. Budgets are 2,400 seconds at 8–10, 210 at 12 and 40 at 16–32, with a 1,600 MiB check after each map. A map can cross the time limit. Independent workspace guards include 11 million entries for a marginal environment, 16 million for a spatial block or split and 2,200 on a split's smaller dimension. Exceptions include elapsed cost. Counters such as swaps and peak bond can be lower bounds if a call aborts before returning its diagnostics.

Initial trial workers overlapped. Two starts deviated from the submitted order. We kept the complete first series and reran **all** 72 headline trials sequentially, in fresh processes in L/W/S, S/W/L, L/W/S order per unbiased case at 8 and 10. The headline jobs did not overlap one another. Other sizes and independent references could still run on the same machine. Medians, minima and maxima appear in [timings](data/timings.csv). Other cases and the right-heavy control have a single trial. Ratios use only identical prefixes passed in all three trials of both methods. Per-layer and per-map means include setup amortized over the prefix.
