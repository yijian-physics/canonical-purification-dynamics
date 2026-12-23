# Test B · What scrambling can change

[Design](PLAN.md) · [Guarded scores](summary.csv) · [One row per sequence and arm](clusters.csv) · [Nonpasses](failures.csv.gz) · [Diagnostics](diagnostics.csv) · [Alternating timing pairs](timing.csv)

**The redesigned four-site lift passed 115/240 primary updates, gaining 35 and losing none against V2.** Its single-context variant made exactly the same pass decisions. Ranked passed all 240, with 120 midpoint and 120 orbit calls. All 125 combined misses had a single-gate optimum above 1% on the actual four-site support. The 35 gains all come from the same uncoupled physical corner, repeated at depth zero or embedded in a longer chain. Treat these as a diagnosis of missing directions. Independent transfer requires a separate interacting test.

| Primary group | Inputs | Fixed loss (nats) | V2 | Single | Combined | Ranked |
|---|---:|---:|---:|---:|---:|---:|
| Seven sites, early | 30 | $4.93\times10^{-6}$ | 30 | 30 | 30 | 30 |
| Seven sites, uncoupled | 30 | ≈ 0 | 25 | 30 | 30 | 30 |
| Seven sites, strong | 30 | .06231 | 0 | 0 | 0 | 30 |
| Eleven sites, preserved | 30 | ≈ 0 | 0 | 30 | 30 | 30 |
| Low bridge, preserved | 30 | $2.47\times10^{-6}$ | 0 | 0 | 0 | 30 |
| Low bridge, changed | 30 | $2.47\times10^{-6}$ | 25 | 25 | 25 | 30 |
| High bridge, both modes | 60 | .34777 | 0 | 0 | 0 | 60 |

Each group and mode has five seeded clusters of six nested depths. The baseline of each sequence is repeated. All 240 incoming tensor digests match the published trial data. These are isolated probes with empty histories, so the combined policy uses the fit alone. The [history revision](../REVISION.md) changes only a method that cannot run on this cold step. The audit verifies a cold-start record for every combined arm. No connected credit follows.

![Guarded error and elapsed solver cost at each depth](depth.png)

Points show medians across three new sequences, shaded bands the full ranges. Depth ticks are categorical. Dashed lines mark 1% error and 4 seconds. Crosses mark at least one budget stop. Incomplete endpoints are omitted from the error curves and counted as nonpasses in all tables.

## Training and actual support

The seven-site uncoupled half-mixture moves by .163134. At depth zero, the original 4/6 joint span has dimension eight. The training residual is $9.38\times10^{-12}$, the outside input norm is $1/\sqrt{2}$, the missed displacement is .115353 and the in-span error is $7.45\times10^{-12}$. The new joint fit acts outside that span and reduces the pre-cut signed error to $1.67\times10^{-11}$. One exterior Haar gate across the old fit boundary doubles the old span and makes V2 pass. Four extra vacuum sites instead allow scrambling strictly outside all 4/6 queries. Then V2 keeps missing and combined keeps passing. This is the same seven-site state embedded through a two-column exterior isometry.

At $V=2,\tau=.5,p=.15$ on seven sites, the four-site optimum is 4.426%. Combined lowers the unrotated guarded error from 10.34% to 4.43%. Only the pre-cut error, here 4.523%, obeys the single-unitary lower bound. Compression can move the result outside this family. At the early interacting point, all three main solvers pass. The worst combined error across the original sequences is .01141%, compared with .07320% for the single-context fit and .04194% for V2.

The **bridge partition fixes six active sites**, with three spectator vacua on either end of a 5+5 product. Its buffer includes two sites per side. Scrambling within a buffer component can move information across the boundary of a *four*-site support. In the low bridge control the six-site optimum stays .00606%. Before scrambling, the four-site optimum is 1.3933% and $L_4=.0007111$. In the change arm after one exterior and buffer layer the smaller-support optimum can fall below 1%. In the preserve arm it stays too large. V2 can even select two sites. Every selected support has separate CMI and optimum records. Fixed V2 4/6 passes 80/240. Wider V2 6/8 passes all 60 low-bridge cases and none of the 60 high-bridge cases. At seven sites it clips to 6/6 and misses all 90. The wider query would touch the eleven-site circuit, so that mode has no 6/8 row.

As a separate spectator intervention, SWAP moves one vacuum on each outer end next to the fixed six-site window on 12 sites. Low-bridge 6/8 pre-cut error rises from .064085% to 2.28186%, dominated after the swap by 2.28102% missed displacement. The four-site support still fails its optimum test. The intervention is outside the four-site method's own union. A changed wider marginal can leave every narrower fit unchanged.

A retrospective alarm from the online training residual at .01 catches 125/125 combined misses, with zero false alarms on the primary inventory. V2's own residual catches 30/160 misses. The combined marginal mismatch at the same threshold catches none. These observations describe clustered examples and provide no general certificate.

## Cost and guard

Each solver gets the shared input copied into its own numerical frame and 4 seconds including setup. The strict score is the maximum signed Frobenius distance over all accepted checkpoints plus measured conversion error, $2\times10^{-8}$ rotation allowance and $2\times10^{-6}$ per input half or single chain. Lift updates split only internal bonds at cap 32. Forty-five of the 240 primary outputs in each of V2 and combined retain larger exterior bonds inherited from the shared input. Requiring **all returned bonds** at most 32 leaves 65 V2 and 85 combined passes. Requiring the incoming tensors to meet this limit too leaves 35 and 55. Ranked uses its own cap.

All primary calls completed. Combined median solver times for seven, eleven and sixteen sites are 36.3, 7.74 and 216 ms. The maximum is .544 s. Primary maximum stored bonds are 64 for each main arm. Maximum local split sizes are 76 and 120 for V2 and combined, and the largest ranked work bond is 128. Process RSS includes preparation and observers. The comparator and redesigned sweeps ran at separate times under shared load. Only the fresh alternating measurements support timing comparisons.

## Held-out circuits and interacting control

Three fresh sequences per group and mode give 144 additional probes on the eight published groups. V2 passes 48/144, single and combined each pass 69/144, and ranked passes all 144. The four-site optimum exceeds 1% on every combined miss. Spectator SWAP controls are separate. Neither main lift passes either endpoint on either bridge, and ranked passes all four. The high-bridge optimum stays 33.740%.

The other 36 fresh probes use an **unpadded nine-site interacting chain** at $V=3,\tau=.175,p=.12$. Motion is .18628, fixed loss .011947 nats and the four-site optimum 1.519%. The largest Euclidean change in a cut's input Schmidt vector between depth zero and 16 ranges from .131 to .355 in the preserve arm and .366 to .506 in the change arm. The maximum rank needed for a .001 tail stays 16. V2 gives 4.010–7.808% guarded error and combined gives 1.711–1.916%. All 36 ranked calls hit the 4 s budget with just the input accepted. This gives no evidence about endpoint accuracy with more time. On all **180 fresh probes** combined therefore passes 69, V2 48 and ranked 144. The .01 residual alarm detects all 111 combined misses with no false positives here.

Across the 424 primary, fresh and SWAP inputs, maximum absolute drift in the two CMIs, loss or optimum is $2.06\times10^{-8}$. Motion drifts by at most $6.72\times10^{-15}$ and sorted density eigenvalues by $1.27\times10^{-14}$. The worst preservation error on any queried union is $1.81\times10^{-14}$ in Frobenius norm. Maximum process RSS including observers and timing runs is 881.1 MiB. Every combined call completes within .751 s.

### Paired costs at matched accuracy

The 54 separate processes alternate arms and depth order across the three new seeds. Every output digest and signed score matches its main counterpart. The table reports median solver times and median totals including physical input construction, in ms. Each listed arm passes both endpoints for all three seeds. The ratio is the median of the three within-sequence solver-time ratios.

| Case | Solver | Depth 0 | Depth 16 | Ratio | Total 0 → 16 |
|---|---|---:|---:|---:|---:|
| Seven-site early | V2 | 10.18 | 9.67 | 1.00 | 25.73 → 25.95 |
| Seven-site early | Combined | 26.69 | 25.83 | .99 | 43.27 → 42.00 |
| Seven-site early | Ranked | 98.30 | 104.21 | 1.06 | 112.89 → 122.61 |
| Eleven-site preserved | Combined | 6.10 | 7.09 | 1.15 | 11.18 → 14.39 |
| Eleven-site preserved | Ranked | 28.71 | 409.52 | 13.37 | 34.19 → 417.28 |
| Sixteen-site low bridge, change | Ranked | 4.64 | 125.55 | 27.04 | 29.44 → 307.01 |

On this padded exterior control, preserving every fit query leaves combined accurate and relatively insensitive to the distant change. V2 misses both endpoints. On the changing bridge, only ranked passes at depth zero. At depth 16 all three pass and median solver costs are 24.64 ms for V2, 150.97 ms for combined and 125.55 ms for ranked. Small sample sizes and host contention limit timing conclusions.

## Data, independent checks and reproduction

The [baseline spool](baseline.jsonl.gz) contains new executions of the original primary comparators. [Frozen runs](frozen.jsonl.gz) have the two new arms at the same primary inputs plus all arms on the fresh and SWAP sets. Merge on case, mode, seed and depth after checking the incoming and outgoing digests. The [timing archive](timing.jsonl.gz) holds one exposure per fresh process. Each JSON line stores input and target digests, guards, setup and observer charges, and one record per submitted arm. Each solver record includes every accepted time and signed distance, wall charge, final tensor digest, retained bond, status and backend. The lift entries include every candidate and the chosen interval. Ranked records include projected dimensions, linear kernels, residuals, work ranks, iteration counts and retries. Solver times are seconds and all raw distances are fractions. Costs in the main sweeps are descriptive. `summary.csv` compares each arm with V2 on that arm's own inventory. Its 32-bond sensitivity columns are hypothetical screens for ranked, whose policy is unchanged.

For a bridge, the exact observer checks orthogonality of the input and its flip separately on the two halves, then uses common exterior frames for both terms in the target. The eleven-site observer compresses the padded tail with QR and retains its triangular factor. The nine-site observer diagonalizes the full physical density and computes the optimum directly on paired rows. For each lifted gate we unfold both uncompressed true roots, and independently QR the two exported tensor trains into a common exterior basis. This gives `true_pre`, `numerical_pre` and the returned post-cut score in `steps`. The V2 training projector is rebuilt for each arm's actual support and complete query union. `training`, `outside` and `missing` describe this observer fit. `inside` and `residual_outside` resolve the submitted gate error in that same span and its complement. `residual` is each submitted gate's own training score. When V2 chooses a narrower halo than it queried, both spans have full dimension 16 on the two-site support. The audit checks both error decompositions, original input identity, full depth and seed coverage, circuit locality, score decisions, fixed-support drift, timing repetitions and every Schmidt spectrum norm.

Use the repository root, the published Python environment, and assertions enabled. The first three Python commands check the distributed data. The remaining commands replay all exposures in a fresh directory. A NumPy Schmidt SVD failed on the first fresh high bridge change sequence, before any depth-8 solver call. Preserve the four completed points. The supplied recovery driver resumes that sequence and retries only failed finite observer SVDs with SciPy `gesvd`. The recovery used one $128\times128$ observer matrix at cut 12 and reconstructed it within $9.84\times10^{-16}$. The archived line includes its matrix digest. On hosts without this exception the ordinary launcher completes, and the recovery driver skips complete units.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d)"
export XDG_CACHE_HOME="$MPLCONFIGDIR"
p=transition_tdvp.context_corrected_lift.scramble
D=transition_tdvp/context_corrected_lift/scramble
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$p.audit"
python3 -m "$p.analysis"
out="$(mktemp -d)"
python3 -Bu -m "$p.run" baseline --out "$out"
if ! python3 -Bu -m "$p.run" frozen --out "$out"
then
    test -f "$out/frozen-055.jsonl.part"
    python3 -Bu -m "$p.recover" 55 --out "$out"
    python3 -Bu -m "$p.run" frozen --out "$out"
fi
python3 -Bu -m "$p.run" timing --out "$out"
python3 -Bu -m "$p.run" pack --out "$out" --dest "$out"
python3 -c 'from pathlib import Path; import sys; from transition_tdvp.context_corrected_lift.scramble.audit import audit; audit(Path(sys.argv[1]))' "$out"
```
