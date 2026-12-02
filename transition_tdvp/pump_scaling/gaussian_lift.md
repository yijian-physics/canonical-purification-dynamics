# Current-root pair lift: exact Gaussian equation and signed extension

For the tested vacuum trajectories, retain the **legacy predictor with zero
projected corrections** as the recommended production setting. The signed
hybrid below corrects the noncommuting Gaussian formula and remains an optional
variant; it has not improved the measured vacuum-trajectory accuracy. The
positive-Gaussian and measured-cross variants are retained to document their
failures and are not recommended for evolution.

The physical-site root `X` remains the only propagated state. At every force
stage, `moments_sweep(X)` contracts the physical covariance `C` of `X²` and the
cross moment `S` of its doubled-chain vector. Neither moment is evolved
independently, and neither receives an exact-time reference. The vacuum still
requires the existing separate rank-opening step.

For the real number-conserving pump with gain Gram matrix `G`, the physical
covariance velocity is

\[
R=G-\tfrac12(GC+CG).
\]

A pair rotation with symmetric coefficient `K`, applied directly to the root,
has covariance velocity `SK+KS`. On the positive Gaussian manifold,
`S=sqrt(C(1-C))`, so the exact Gaussian root force is obtained by solving

\[
SK+KS=R.
\]

This is an `N` by `N` coefficient equation computed from the current spatial
root; applying its pair operator and projecting the resulting root force into
the physical-site tangent space remain tensor-network operations. At zero
onsite gain, the known empty dark orbital is excluded from the coefficient
solve; measured dark leakage is reported rather than removed by this solve.

The legacy predictor instead solves

\[
CK+KC=\tfrac12(SG+GS).
\]

On positive Gaussian roots, these agree when `C` commutes with `G`, including
the exact trajectory from the vacuum. They differ on general Gaussian states
with rotated occupied modes.
In the eigenbasis of `C`, write `n_i` for occupations, `q_i=1-n_i`, and
`s_i=sqrt(n_i q_i)`. Then

\[
K^{\rm exact}_{ij}=G_{ij}\frac{q_i+q_j}{2(s_i+s_j)},\qquad
K^{\rm old}_{ij}=G_{ij}\frac{s_i+s_j}{2(n_i+n_j)}.
\]

Their difference can be evaluated without subtracting nearby values:

\[
\Delta K_{ij}=
\frac{G_{ij}(\sqrt{n_iq_j}-\sqrt{n_jq_i})^2}
{2(n_i+n_j)(s_i+s_j)}.
\]

`coefficient_hybrid` uses the legacy coefficient formed with the **measured,
signed** `S`, then adds this noncommuting correction formed from `C`. It is
exact on the positive Gaussian manifold and preserves the legacy signed
response on commuting roots. Outside that manifold it is a closure, not an
exact solution of the full projected Sylvester equation. The existing bounded
projected correction remains a separate optional algorithmic component.
Even on a Gaussian input, projecting the exact ambient pair force into a finite
physical-site tangent space need not solve the projected Sylvester equation:
the tangent projection and multiplication by `X` need not commute. Thus neither
zero-correction predictor should be described as a converged full S-II-P solve.

## Why the positive Gaussian coefficient alone fails late

Finite-rank compression can generate a tiny negative hole amplitude. Its
contribution to `C` is a positive square, while its measured cross moment changes
sign. Replacing that signed cross moment by the positive square root of
`C(1-C)` discards the information needed to damp this error near a filled mode.
For one commuting mode the legacy/hybrid coefficient is proportional to signed
`S`; the positive-Gaussian coefficient is proportional to its magnitude. A
negative hole amplitude is therefore damped by the former and amplified by the
latter. This is an off-manifold instability, even though the Gaussian formula
is exact on positive Gaussian inputs.

The measured-`S` solve exactly matches the unprojected covariance velocity on a
non-Gaussian root. Its implementation deliberately rejects material negative
cross eigenvalues. Small negative cross eigenvalues nevertheless occur on
otherwise accurate, compressed trajectories, so that domain check makes this
variant unsuitable as the default. Allowing an indefinite cross metric would
introduce cancellation in its Sylvester denominators; it was not silently
enabled in these experiments.

## Validation and matched trajectories

`numerics_test.py` checks the Gaussian, measured, and hybrid lifts against the
full dense Sylvester source for independent random noncommuting Gaussian roots
at `N=3,4`, with and without onsite gain. It separately checks covariance
velocity on a non-Gaussian root and the signed commuting response. A pumped
vacuum raises an explicit request for separate rank opening.

`gaussian_diagnostics.py` generates `results/gaussian_lift_diagnostics.json`
and `.csv`. On its random Gaussian inputs, `||[C,G]||=0.696–1.226`; the legacy
full Sylvester relative defect is `0.092–0.156`, while the corrected formulas
have defects near `1e-15`. On stored numerical roots at `t=0.125`, the full
projected defect barely changes: non-Gaussian/truncation error dominates those
states. Matching covariance velocity alone does not establish controlled root
accuracy.

The N8 onsite-gain-1 trajectory comparison uses state cap 16, force cap 24,
local tolerance `1e-4`, the same separate opening, BS32 integration, endpoint
force reuse, and no projected correction or dark-support retraction. Every
accepted endpoint is independently scored in global signed-root distance.

| Pair predictor | Reached time | Maximum signed-root upper bound | Outcome |
|---|---:|---:|---|
| Legacy | 8 | 0.000783686 | Completed |
| Positive Gaussian | 5.9536 | 0.0795719 | Sign-budget stop |
| Measured cross | 3.0419 | 0.000790010 | Negative-cross domain stop |
| Signed hybrid | 24 | 0.000783709 | Completed, terminal 0.000686170 |

The hybrid run uses 91 accepted steps, no rejected steps, and 5.28 seconds of
evolution plus 1.64 seconds of scoring on this workstation. It has essentially
the same early peak error as the legacy predictor; this experiment establishes
stable extension, not an accuracy advantage or large-size scalability.

For the original pump, the N16 hybrid run at state cap 32, force cap 48,
local tolerance `3e-4`, and no dark-support retraction reaches `T=24` with peak
signed upper bound `0.00679143` and terminal bound `0.00557333`. It takes
83 accepted steps, zero retries, 58.52 seconds of evolution and 12.58 seconds
of scoring. The matched legacy peak is slightly smaller, `0.00671865`.
Thus the hybrid also preserves long-time branch stability without onsite gain,
but this nearly commuting vacuum path does not show a trajectory-accuracy
advantage from the noncommuting correction.

`results/gaussian_late_failure.json` records the dense branch diagnosis. The
failed Gaussian root has negative-root Frobenius norm `0.07949`, minimum
measured cross eigenvalue `-0.07708`, and cross/Gaussian mismatch `0.15858`.
Its covariance-velocity defect is `0.0580`, versus `5.20e-5` for the signed
legacy force evaluated on that same root, despite nearly equal force norms.
The successful legacy root at `t=8` has only `3.08e-4` negative-root norm and
minimum cross eigenvalue `-7.91e-7`. Strict cross positivity would reject that
otherwise acceptable state. Both negative experiments are retained in full.
