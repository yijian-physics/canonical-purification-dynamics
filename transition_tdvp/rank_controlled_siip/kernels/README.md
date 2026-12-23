# Frozen contractions and a symmetric preconditioner

[Frame driver](frames.py) · [Frame measurements](measurements.csv) · [Metric](pinched.py) · [A+B comparison](pinching.csv) · [Tests](kernel_test.py) · [Audit](audit.py)

## What the directional sweep saves

Write $K=D+T+T^{\mathsf T}$ in real Hermitian tangent coordinates, with $D$ block diagonal and $T$ strictly lower triangular by insertion site. The [old real action](../../compact_siip/real_action.py) stores an insertion train and projects its product with $Y$ at every call. Its open right tiles include the larger transient tangent dimension. An [earlier insertion path](../../compact_siip/action.py) precomputes open factors, but separately contracts suffix and prefix insertions and stores a list of all the vector-dependent prefix terms.

The [directional sweep](../../compact_siip/sweep_action.py) applies $D+T$ in forward order. The reverse pass is the transpose of the strict recurrence for $T$. Each pass carries a single moving, closed environment, with a bra bond, an operator bond and a ket bond. The stationary cache contains bases, complements, real operator rails and closed prefixes and suffixes. Extra room buys open entry and exit projections and diagonal factors. If an open tensor cannot be cached, the action reconstructs it or uses column slabs. The solver discards the cache when the equation changes. This avoids truncating the trial vector, which could break both linearity and symmetry.

A separate [pivot representation](../../compact_siip/sweep_tiles.py) works in the existing bounded two-arm contractions. It requires both outer cuts one step beyond the pivot to be saturated. In that case the adjoining pair variations span the sum of the spaces fixed on either arm. Project each pivot slice $Z$ to $Z-(I-LL^\dagger)Z(I-R^\dagger R)$, with $L,R$ the orthonormal arm bases. Hermiticity leaves three independent pivot blocks, weighting the off-diagonal block by $\sqrt 2$ for the Frobenius norm. Lift once at entry and read back once at exit. Recheck the unshifted equation using the original tile action. When the saturation test fails the general tile action remains available.

## Matched measurements

Each [fixture](frames/) records digests for the physical MPO, canonical bases, complements, physical projected source and independent test vector. The 7- and 9-site probes use static TT-SVDs of the principal root at $\ln 2$ and $V=0.5$, with caps 40 and 80. They are offline equation inputs. The 10-site polarized probe freezes the third force of `scaling.Policy()`. Pump frames start at the incoming root after initial rounding, with the one-site or two-site source as appropriate. All action variants in a fixture have exactly the same frame and source. Each action receives a fresh process. One random-vector evaluation checks agreement before the timed cold solve.

The table reports seconds with allocation tracing active. Calls include the residual check. The pivot has an additional original-action check in the total. Setup includes fixed-factor construction and total includes setup, Krylov work and checks. Independent test vectors, frame assembly and physical source generation are excluded from these fixed-equation timings. Process RSS covers the whole worker. The ledger also gives traced peaks including setup. Per-call medians belong to one solve. Concurrent host load varied, so these comparisons do not estimate reproducible end-to-end speedups.

| Frame | Calls | Method | Setup, s | Median call, s | Setup + solve, s | Peak RSS, MiB |
|---|---:|---|---:|---:|---:|---:|
| 7 spins | 30 / 30+1 | Tiled / pivot | .0025 / .0025 | .00215 / .00050 | .075 / .034 | 68 / 68 |
| 9 spins | 40 | Tiled / sweep | .016 / .421 | .0625 / 1.765 | 2.56 / 78.46 | 113 / 713 |
| 10 polarized | 13 | Real / sweep | .017 / 1.054 | 2.520 / .913 | 33.83 / 13.02 | 1232 / 891 |
| Pump 16, width 2 | 49 | Real / sweep | .006 / .133 | .153 / .083 | 7.99 / 4.34 | 174 / 131 |
| Pump 32, width 1 | 22 | Original / sweep | .025 / .245 | .622 / .312 | 13.50 / 7.04 | 173 / 190 |
| Pump 32, width 2 | 11 | Real / sweep | .045 / .669 | 1.798 / .663 | 19.67 / 7.97 | 440 / 404 |
| Pump 64, width 1 | 7 | Original / sweep | .059 / 1.453 | 2.364 / 1.656 | 16.47 / 12.84 | 344 / 517 |
| Pump 64, width 2 | 7 | Real / sweep | .110 / 1.329 | 7.312 / 3.724 | 51.60 / 27.26 | 1507 / 826 |

The older insertion method took 6.94 s on the 16-site equation including setup, with median call .136 s and RSS 163 MiB. The general sweep took .886 s on seven sites. The direct pivot was preferable where it applied, and the nine-site comparison strongly favored keeping the original tile action. Long one-site probes exchanged memory for speed. The two-site sweep reduced peak memory on every measured long-chain frame.

Two qualifications matter for these kernel diagnostics.

- The direct RealAction comparison on the polarized input bypassed the outer controller's leading-tensor forecast of 135,465,792 bytes, above its 96 MB limit. This exploratory kernel comparison stayed within the 2 GiB worker guard. The sweep fitted its leading temporary under 96 MB. Matched trajectory comparisons retain the actual guards.
- These are **limited cold solves**. Only the seven- and nine-spin frames converged to their requested tolerance. On the other frames an iteration limit ended both solves. The target was $2\times10^{-5}$ for width two and $2\times10^{-4}$ for width one. The fixed-vector products agreed to better than $10^{-13}$ relative in all 18 measurements. Lanczos iterates are more sensitive to roundoff. The largest relative solution change was $1.33\times10^{-5}$ on the 16-site pump after 48 iterations. These diagnostics give no independent evidence for physical trajectory accuracy.

## A symmetric pinched metric

The local auxiliary operator drops only the two off-diagonal blocks at the bounded central pivot. The two remaining blocks each have one eigensystem. For each pair of eigenspaces divide by the eigenvalue sum floored at 5% of the largest absolute block eigenvalue. This defines a strictly positive map on Hermitian tiles. Its tangent compression $M$ is positive definite because the tangent embedding is isometric. For zero or invalid scale the constructor rejects the metric. The signed operator $K$ remains unshifted, even when singular or indefinite.

[The implementation](pinched.py) uses the short recurrence for MINRES on $M^{1/2}KM^{1/2}$ with right-hand side $M^{1/2}b$. Storing the Lanczos vector as two representatives $v$ and $Mv$ with $v^TMv=1$ avoids forming square roots of the compressed metric. If $m$ is the smallest inverse denominator factor, then $M\succeq mI$. The stopping estimate uses $\|b-Kx\|\le\|M^{1/2}(b-Kx)\|/\sqrt{m}$. Each solver checks the true unshifted residual at exit, including on breakdown. An incompatible right-hand side can still miss the tolerance. A compatible singular system can return a different null-space component. [Tests](kernel_test.py) cover rotated complex rank-one projectors, indefinite inputs, null sources, inconsistent null-space data, unequal cuts, linearity, symmetry and direct dense products.

At the same cold tolerance $2\times10^{-5}$, the [seven-site probe](pinching/probe7.csv) took 29 iterations with plain MINRES and 13 with the metric. Solve times were .077 and .075 s respectively. For [nine sites](pinching/probe9.csv) iterations fell from 39 to 22, but the solve grew from 2.64 to 3.14 s. Applying the metric cost 1.57 s in addition to .044 s setup. Its arrays occupied 6,422,528 bytes at nine sites. Both metric solves met the tolerance with unshifted residuals $6.79\times10^{-6}$ and $9.07\times10^{-6}$.

## Trajectory check of the metric

The [trajectory driver](precondition.py) replaces only the linear solver on `scaling.Policy()`. Both arms take cold starts, use the same relative stopping rule with at most 48 Krylov steps, and run the seven-site interacting A and twelve B layers with a shared 360 s limit in each independent process. Every signed endpoint, including partial exposures, is compared to a physical principal root with $2\times10^{-6}$ numerical margin. This is a single exploratory pair.

| Seven sites | Plain MINRES | Pinched MINRES |
|---|---:|---:|
| A / B, s | 15.81 / 9.32 | 12.07 / 9.48 |
| Solver / observation, s | 25.13 / .82 | 21.55 / .76 |
| Peak RSS, MiB | 97.5 | 101.0 |
| Stored / temporary rank | 40 / 128 | 40 / 128 |
| Rank / time-step retries | 1 / 3 | 1 / 3 |
| Coupled equations / tolerance misses | 305 / 10 | 298 / 1 |
| Iterations / calls | 6807 / 7112 | 3913 / 4211 |
| Action time, s / ms per call | 16.24 / 2.28 | 7.05 / 1.67 |
| Metric setup / application, s | 0 / 0 | .45 / 6.88 |
| Largest raw A / B | .25284% / .24533% | .08491% / .05011% |
| Guarded peak, time | .25304%, .24914 | .08511%, .12000 |

The two paths differ after the first correction. Conditioning can change the component of motion selected among weakly constrained directions. Fewer Krylov steps did not consistently reduce total cost, especially on nine sites. The metric remains an experiment outside the default policy.

## Replay

Run at the repository root. For the saved measurement audit omit the last four lines. `--out` creates fresh result directories. The [audit](audit.py) checks source hashes, fixture identities, timing and memory consistency, recomputes tolerance flags and verifies the trajectory decisions. The measured `sweep_tiles.py` predates an optional timing callback in `solve`. The frozen probes call `Pivot` directly. For these saved records the audit reverses only the two callback edits in memory before hashing. Replays use the current source digest.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
d=transition_tdvp.rank_controlled_siip.kernels
python3 -m pytest -q transition_tdvp/rank_controlled_siip/kernels
python3 -m "$d.audit"
out=$(mktemp -d)
python3 -m "$d.frames" --out "$out/frames"
python3 -m "$d.precondition" --out "$out/pinching"
python3 -m "$d.audit" --root "$out"
```
