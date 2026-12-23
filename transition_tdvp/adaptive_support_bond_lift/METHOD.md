# Local transport with adaptive support and bond dimension

[Implementation](solver.py) · [Policy freeze](frozen.sha256) · [Plan](PLAN.md) · [Report](REPORT.md)

## Objective and scope

Write $Y$ as an MPO with one physical and one reference qubit per site. A unitary on paired sites preserves the Frobenius norm. The desired **signed amplitude** is the principal root. Overlap magnitude, fidelity of $YY^\dagger$ and agreement of a few marginals would each permit errors in this amplitude. The physical map acts on $S$, the paired gate on $W=S\cup B$, and the target predictor reads $R\supseteq W$. With $E=W^c$, exact normalized roots unfolded on the paired rows of $W$ obey the [single-update bound](../cmi_loss_lift/REPORT.md)

$$
d_*^2(W)=\min_{U^\dagger U=I}\|UX_*-Z_*\|_F^2
=2-2\|Z_*X_*^\dagger\|_1
\ \le\ L_W=I_\rho(S:E\mid B)-I_{\Phi(\rho)}(S:E\mid B).
$$

Expanding the square reduces minimization to a polar overlap. Compute it in the joint column span to avoid subtracting nearly equal numbers. $L_W$ is the full entropy gain minus the gain on $W$, in nats. Small loss suffices for existence. Large loss gives no obstruction on its own. Use $d_*$ to diagnose the best single gate on the **exact** input before compression. Neither quantity enters production. A state can have large CMI and little change in CMI. Repeated accurate local updates still need control of accumulated error.

## What stays fixed

The [published predictor](../context_corrected_lift/predict.py) uses the incoming paired block. Center the train at the map, leaving exterior isometries. Unfold a context as matrices $B_a$ indexed by the two exterior legs. For embedded Kraus operators $K_i$ form

$$
A=\sum_a B_a B_a^\dagger,\quad C=\sum_i K_i A K_i^\dagger,\quad
D_i=\sqrt A K_i^\dagger(\sqrt C)^+,\quad
T_a=\tfrac12\sum_i(K_i B_a D_i+D_i^\dagger B_a K_i^\dagger).
$$

These are local physical matrices of dimension $2^r$. The support inverse omits eigenvalues below $2\times10^{-14}$ times the top eigenvalue. The formula would transport the exact global positive root with global coefficients. Replacing them by marginal coefficients is an approximation. No complete-state root, circuit reconstruction, global sign selection or alternate solver is called.

Project each prediction back through the exterior isometries to the **same** $W$ columns. Use the largest region, both valid one-site trims containing $W$, and $W$ itself if absent. As in [the predecessor](../context_corrected_lift/METHOD.md), average the projected targets with weights $0.12^{r-k}/(1+\mathrm{gap}/.005)$ for size $k$, using distance from the largest region's projection as the gap. Determine a compact polar unitary on the joint incoming and predicted span. The orthogonal complement sees identity. For more than 48 exterior columns, compress the common right space of the input at $10^{-11}$ and charge the full residual. Check basis orthogonality and rotation unitarity with the inherited $10^{-8}$ rejection threshold. The alternative SVD driver is used only on nonconvergence in the proposal or split. All attempts are charged.

The winner alone receives the unchanged [Revised correction](../context_corrected_lift/feedback.py). It stores one physical discrepancy on the last active interval and transports only the overlap. An intervening coherent gate, disjoint gate or age three resets eligibility. The correction uses gain 1.6 and a .002 action bound. A rejected corrective unitary leaves the provisional gate in place. Compose and verify before the only split. The memory carries historical influence beyond the fresh query union. Logs distinguish its cumulative interval and age from the current fit interval.

## Spatial decisions

Center each possible interval using the same deterministic boundary rule. Clip widths at $N-1$, skip duplicates and allow at most four proposals. Let $c_w$ be the product of exterior dimensions of $W$. Start at 4/4 unless $N>6$, $c_4>32$ and $c_6\le\min(64,c_4)$. Then start at 6/6. A tall polar with few occupied columns can be cheaper than a small square polar. This is a geometry heuristic. No observer rank or case label is used.

Use the following local diagnostics on each provisional uncompressed action. $e=\|UX-T\|_F$ measures fit to its own target. $f$ is the larger of the physical and conjugate-reference marginal Frobenius defects against the mapped incoming marginal. $a$ is the largest-context predicted norm deficit in absolute value. $\ell$ is the norm outside the active exterior isometries, obtained by subtracting squared projected norm from squared mass, and $g$ the maximum context disagreement. The rules are empirical.

| Current | Attempt next when | Next |
|---|---|---|
| 4/4 | $\max(e,8f,50a)>.0015$ | 4/6 |
| 4/6 | $\max(e,5f,\ell,g/4)>.008$ | 6/8 |
| 6/6 | $\max(e,8f,15a)>.005$ | 6/8 |

When two gates compete, embed the incumbent on the larger numerical block. Compare both on the **new target** with tolerance $10^{-7}$, recording both distances and the change in predicted action. The simple trigger instead takes the wide fit whenever its initial 4/6 residual reaches .01. Do not interpret smaller training loss on another target as evidence of better physical accuracy.

A preflight estimates complex128 scratch as $16(14P+16b+12p^2+18\,4^r)$ bytes. Here $P$ is the largest nested block in the proposed region, $b=4^wc_w$ and $p=\min(4^w,2c_w)$. Above 1 GiB refuse before fitting. If eligible try $W$ without the halo, retain a completed candidate or fail. A refused region reads no tensor entries for prediction. The screen is an estimate, separate from the process watchdog. Canonical gauge moves, whole-train snapshots and metadata about tensor dimensions are not fitting queries. Store actual query bounds including rejected fits. A snapshot restores the incoming center, train, counters and history on exceptions. No benchmark retries a failed exposure.

## Bond decisions

For an accepted uncut block, process each internal cut in order. Let $s_i$ be the singular values of the current unfolding, $D(k)=\sqrt{\sum_{i>k}s_i^2}$ and $\epsilon=2\times10^{-5}$. With $m=w-1$ cuts the natural rank is the first positive $k$ with $D(k)^2\le\max(10^{-26},\epsilon^2/m)$. For $h$ prior physical factors and the selected training residual $e$ (zero for coherent gates) use

$$
A_{\rm cut}=\frac{\min(.0005,\max(\epsilon, .1(.01-e)))}{\sqrt{1+\min(3,h)}}.
$$

Divide the remaining squared allowance equally among remaining cuts. Pick the smallest **tier** in 32, 48, 64, 80, 128 whose squared tail fits, falling back to 128. Keep the smaller of this tier and the natural rank. Thus the numerical cutoff still governs ranks below a chosen tier. This soft local budget gives no guarantee on physical error. Recompute the next spectrum on the retained prefix. This single pass avoids any destructive trial split or reuse of obsolete downstream spectra. Later ranks can shrink. The maximum applies to new split bonds, including coherent factors. Report inherited and whole-state ranks separately.

With absolute discarded norms $D_i$, final unnormalized norm $s$ and isometric exteriors, the compression and normalization displacement is $\sqrt{\sum_iD_i^2+(1-s)^2}$. The spin observer also measures it directly. If the signed error before compression is dominated by incorrect prediction, even exact retention may fail.

## Pseudocode

```text
advance(train, map, support, memory)
    snapshot the input
    if coherent
        verify and apply paired conjugation
    else
        center on support and choose first window from dimensions
        while an admissible new window remains
            screen temporary storage and log any refusal
            transport the original block in nested contexts
            project, average, fit the compact unitary and verify
            compare with the incumbent on this target
            choose the next proposal from local diagnostics
        check the union of all realized queries
        apply the single overlap correction to the winner if eligible
    split once from the uncompressed action
        at each cut recompute its spectrum, choose tier and truncate
    normalize once and store the post-cut discrepancy if applicable
    append one checkpoint and account for all candidate work
    on exception restore snapshot, record the failure and propagate
```

A local block needs $4^r$ times its two exterior dimensions in complex entries. The fit avoids a dense $4^w$-row unitary, but memory and runtime can grow steeply with the exterior dimensions and the fitting width. Per-step snapshots copy the train. The diagnostic history grows with the number of operations. Only a bounded counter and the latest eligible discrepancy affect subsequent decisions.
