# Adaptive unitary lift with overlapping prediction windows

[Opt-in controller](lift.py) · [Unit tests](lift_test.py) · [Development screen](development/lift_prototypes.csv) · [Stage diagnostics](development/lift_fit.csv)

## Fitting a single unitary

Represent the current Hermitian physical root in the real local operator coordinates of [Local](../interacting_scaling/policy.py). Let $X$ be the matrix of an active interval of $w$ paired spins, with its left and right exterior bonds combined as the column index. The surrounding cores are isometric. Use the leading exterior directions $Q$ to form $B=XQ$, retaining up to 20 columns at norm tolerance $3\times10^{-5}$. The [local response](../predictor_drift_lift/response.py) maps $B$ to a proposed target $T$ in this frame.

For every admissible spectator interval, form its own estimate $T_s$ and compressed input $B_s$ **on the same input**. Restore the exterior column coordinates of the response increment and apply the adjoint $F_s$ of the spectator isometry to fold it back into the active interval. The alternative target is

$$
T_{\rm ctx}=B+\frac{1}{|S|}\sum_{s\in S}F_s\!\left[(T_s-B_s)Q_s^\top\right]Q .
$$

The spectator can be one site on the left or one on the right. Both contribute when available. At a boundary or resource cutoff there may be only one. Given either proposed target $D$, compute

$$
U_D=\mathop{\rm argmin}_{U^\top U=I}
\left(\|UB-D\|_F^2+10^{-8}\|U-I\|_F^2\right).
$$

A polar decomposition on the joint span of $B,D$ gives the identity-extended gate. Apply it to all columns of $X$, then split by TT-SVD with bond cap 32 on new internal bonds, the published cut tolerance and normalization. The accepted physical output always comes from a **single** unitary before compression. The Hermitian coordinate gate extends complex linearly to the doubled physical sites.

## Numerical policy

1. Compute the desired local density $\sigma=\sum_i K_i\rho_{\rm span}K_i^\dagger$ directly from the incoming MPO on the supplied span. Choose three, four or five sites using the local density change thresholds $4\times10^{-6}$ and $4\times10^{-5}$, including the operation and leaving an exterior. Use the original centered, clamped position.
2. Measure the direct target's retained-column fit defect $s=\|U_TB-T\|_F$. From five sites, permit a sixth if $s>\operatorname{clip}(0.0008/M,5\times10^{-6},4\times10^{-5})$, $M$ is the planned map count, and the six-site interval is proper and has at most 160 exterior columns. This is a support selector. The final direct and context trials use the same chosen width.
3. Compute the direct trial. Attempt overlapping prediction for widths five and six when the density change exceeds $2\times10^{-5}$. Six-site gates require $s>10^{-4}$ for this extra computation. Each prediction interval is proper, spans at most seven sites and has at most 64 exterior columns. These limits bound the more expensive spectator contractions.
4. Compute the full physical marginal discrepancy on the operation span after the trial split, separately from the retained response. Accept the alternative only if this discrepancy does not increase and its split displacement is at most the larger of $4\times10^{-5}$ and 1.25 times the previous trial displacement. A rejected alternative is discarded. Each trial operates on a private core list and accepted tensors replace only the affected interval. A failed channel restores the prior live state.

The frozen setting is `balanced=True, grow=True, feedback=False`. Time includes the support probe, alternative fits, checks and discarded trials. The gate costs depend on both width and exterior rank. A real block holds $4^w\chi_L\chi_R$ elements. The largest extra spectator block permitted is $4^7\cdot64$ real doubles (8 MiB), in addition to the response arrays and contraction workspace. A rank-32 bulk core stores at most 32 KiB of real doubles. Untouched input bonds can exceed 32.

## Why the feedback trial is separate

The published short virtual message can reach only an equal or immediately adjacent window start. On the 11-site five-way split the starts within a sweep are 0, 1, 3, 5 and 6. The legacy solver takes a message on 10 of 25 maps, with maximal age one. It never carries it to the next visit of the same support.

The experimental `feedback=True` variant instead saves **only** the post-split physical mismatch $R=\sigma-\rho_{\rm accepted}$ at each span. One three-site record costs 1024 bytes of complex128 data. Old mismatches are transported under intervening channels, including the new visit. For partial overlap each Kraus must factor across the cut with the discarded factor proportional to an isometry. Otherwise the record expires. Coherent updates invalidate all messages. The horizon is $H=\min(M,2N)$ updates. A new record replaces the old one, so natural changes of the density are never added as a second source.

At a revisit, solve $\sigma A+A\sigma+10^{-6}A=R_{\rm transported}$ on the local physical span. Apply the symmetrized tangent $(AD+DA)/2$ to the target matrices after embedding $A$ in the active interval. Dampen by $0.7\exp(-\mathrm{age}/H)$, with the shift norm capped by both $8\times10^{-4}$ and 10% of the predicted movement. Skip negligible or unreliable records outside $(10^{-10},0.01)$ in norm, negligible current mismatch and tiny local changes. The full alternative trial must pass the same post-split consistency test. The ablation transports mismatch across revisits successfully. This does not establish that correcting a local mismatch improves the canonical purification.

## Development evidence

Every entry here is a raw peak global error in percent from development alone. The fixed-width variants estimate one response per context and fit directly to it, without the later acceptance test. The `screen` stage tests the alternatives independently with that test. The `frozen` stage adds the six-site spectator threshold to limit work and removes unused message storage when feedback is off.

| Variant | s11c-5 | r11c | r9d |
|---|---:|---:|---:|
| Direct fit, growth off, messages off | 1.203 | 5.746 | 31.127 |
| Checked context, growth off | 1.149 | 5.236 | 30.353 |
| Growth alone | 0.238 | 1.390 | 15.005 |
| Frozen growth and checked context | 0.151 | 1.296 | 14.275 |
| Frozen plus feedback | 0.151 | 1.297 | 14.275 |

The largest gain here comes from widening the **gate**. At fixed width five a direct, unchecked two-context target did reach 0.994% on s11c-5, but some proposals worsened the independently measured marginal. Enforcing the local check sacrifices that narrow pass. A six-site gate plus the checked contexts passes comfortably. On s11c-5 the additional feedback trial was accepted 18 times and slightly worsened the peak from 0.15076% to 0.15078%. The production policy keeps no such record. Both the original repeat and the strong projection still fail on these development inputs.

## Stage diagnostics

Run `python3 -m transition_tdvp.accumulation_control.lift_probes` from the repository root with the study thread settings. This is an offline replay, excluded from timings. `ACC_OUT` directs its CSV into a separate output directory. Each accepted gate is compared to the unregularized minimum over orthogonal actions on the retained columns by a second thin QR and SVD. The minimum describes the proposed target in the active frame. It does not certify the physical global error.

- `prediction` is $\|T-B\|_F$ for the selected target. `optimal_gap` is the minimum unitary fit error, and `fit_gap` measures the regularized action.
- `pred_marginal` uses the retained target, `fit_marginal` uses the complete pre-split acted block, and `post_marginal` uses the accepted physical output. `mass` is discarded squared weight. `split` includes the final renormalization. `unitary` checks the compact rotation and basis.
- `feedback_cos` measures the transported mismatch against the current trial discrepancy. `same_site_cos` instead compares raw, consecutive accepted physical discrepancies at the same span. Values from very small discrepancies are numerically fragile. Global vector alignments and fresh-input errors are measured separately.

On s11c-5 the frozen controller's maximum target fit gap is $2.79\times10^{-4}$ or less, while the split displacement stays below $2.26\times10^{-5}$ and the unitarity defect below $4\times10^{-14}$. The largest post-split local discrepancy is below $1.89\times10^{-6}$. These distinct scales explain why the marginal test alone cannot establish the 1% target.

| Five-way development split, maxima | Published fit | Adaptive candidate | Candidate + feedback |
|---|---:|---:|---:|
| Best retained unitary gap | 0.00080270 | 0.00027729 | 0.00027740 |
| Actual retained unitary gap | 0.00080271 | 0.00027825 | 0.00027835 |
| Marginal defect after splitting | 0.00001629 | 0.000001879 | 0.000001724 |
| Split displacement | 0.00002592 | 0.00002254 | 0.00002255 |
| Stored message array bytes | 1,179,648 | 0 | 5,120 |

The fitted gate nearly exhausts the available unitary fit on each chosen target. The feedback ablation reduces the largest marginal defect further but leaves the global peak slightly worse. The main improvement on this path comes from changing what the gate can act on and how its target is predicted.
