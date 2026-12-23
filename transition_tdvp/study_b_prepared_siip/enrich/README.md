# Does late residual enrichment recover a limited first correction?

The interior update needed the wider first correction in these trials. Selecting residual directions at the second correction increased the error relative to an unrestricted correction with the same output cap. Both approaches produced identical final bond profiles on each input. This post-freeze diagnostic is separate from the controller and its benchmark scores.

| First and final caps | Interior signed upper | Seconds | Second bath signed upper | Seconds |
|---|---:|---:|---:|---:|
| 36, 36 | 3.4039% | 1.246 | 0.16181% | 1.472 |
| 36, 76 | 1.7973% | 1.321 | 0.15941% | 1.319 |
| 36, 76 selected | 1.9453% | 1.462 | 0.15965% | 1.362 |
| 76, 76 | 0.6566% | 2.368 | 0.14850% | 1.521 |

Each row uses separate cold processes for the nine-site interior at $V=1.4,t=.85$ and second bath at $V=.5,t=\ln 2$. These single timings do not establish speed ratios. The input and single physical endpoint are graded against independent dense principal roots with the .000002 guard. The first correction is an internal Newton iterate. Only the final row passes the interior test.

All arms start with one fixed-cap endpoint correction, with early exits, retries and orbit shortcuts disabled. The second correction refreshes the target from the same original input at cap 76 in **every** arm. In the orthonormal Hermitian two-site frame of the current iterate $Z$, form $b=B^*(\Phi(X^2)-Z^2)$. At each cut remove the represented right subspace and the represented left subspace from its block to obtain the double complement $D$. The frame already removes the left subspace except at the final cut. Keep the leading left singular vectors $U$ of $D$ up to the available $76-r$ slots above a relative numerical floor. The selected orthogonal projector $P$ preserves one-site motion and replaces each double complement $D_v$ by $UU^T D_v$. Apply MINRES to $PKP v=P b$ with $K=B^*\{Z,B\cdot\}$. The other arms use $P=I$. This restricts directions in the solve while retaining the full tiled action cost. The final retraction controls the actual bond dimensions.

The timed region includes both corrections, both input compressions, residual SVDs, projection, a full unselected residual check and retraction. Input loading and dense grading are separate. Each JSON file includes the first solve under `first` and second solve metrics at top level. For the interior the selected solve left 11.34% relative residual in the full two-site frame versus 0.53% for unrestricted expansion. Large residual singular values alone can therefore miss important Sylvester directions.

## Replay from the repository root

Run the following in the study environment. Replays print outcomes and preserve archived measurements. Use `--save` on the probe only in a disposable copy to replace timings.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
D=transition_tdvp/study_b_prepared_siip
d=transition_tdvp.study_b_prepared_siip
python3 -m "$d.enrich.audit"
python3 -m pytest -q -p no:cacheprovider "$D/enrich"
export PREPARED_BANK="$(mktemp -d)"
python3 -m "$d.bank.build" i9v1.4t0.85 s9v0.5
for key in i9v1.4t0.85 s9v0.5; do
    for mode in limited expanded select uniform; do
        python3 -m "$d.enrich.probe" "$key" "$mode"
    done
done
```
