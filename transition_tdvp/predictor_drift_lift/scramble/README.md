# Test B · Cold prediction under scrambling

The new predictor reduced both target error and pre-cut action error on **28 of 28 matched six-site diagnostics**. The fully adaptive policy passed **146/240** primary exposures against **150/240** for the published lift and **240/240** for ranked S-II-P. All four losses of coverage came from the four-second budget in a single seeded low-loss bridge sequence. The [predeclared Test B gate](PLAN.md) passes. A more serious limitation emerges on the separate nine-site transfer panel. The new fit can look accurate enough locally to stop too soon.

![First-attempt coverage, pre-cut errors and matched diagnostic comparisons](scrambling.png)

## Coverage

All columns are fresh first attempts. The label `published` refers to the unchanged Adaptive algorithm. Its archived count was 148/240. Counts below include all time and resource failures. The new seed block uses 709381–709383. Primary depth series use five seeds per preparation and mode. Read each preparation and seeded sequence as one cluster. Depths are nested and repeat the same input at zero. The figure shows the median and range across the five strong-interaction clusters. The 28 diagnostic pairs include repeated depth-zero controls and do not represent 28 independent draws.

| Exposure set | Inputs | Published | Joint | Ranked |
|---|---:|---:|---:|---:|
| Seven sites, strong | 30 | 0 | 0 | 30 |
| Seven sites, early or uncoupled | 60 | 60 | 60 | 60 |
| Eleven sites, exterior | 30 | 30 | 30 | 30 |
| Low bridge, change | 30 | 30 | 30 | 30 |
| Low bridge, preserve | 30 | 30 | 26 | 30 |
| High bridge, both modes | 60 | 0 | 0 | 60 |
| **Primary total** | **240** | **150** | **146** | **240** |
| Spectator SWAP pairs | 4 | 2 | 1 | 4 |
| Original unpadded nine-site V=3 | 36 | 36 | 26 | 0 |
| Prior transfer, V=3 | 36 | 36 | 24 | 0 |
| Prior transfer, V=3.25 | 36 | 36 | 36 | 36 |
| Prior early, exterior and low bridge | 54 | 54 | 53 | 54 |
| Prior farther seven, nine and V=3.25 controls | 42 | 42 | 42 | 19 |
| **Additional prior inputs** | **208** | **206** | **182** | **113** |
| New V=3, change | 18 | 15 | 6 | 0 |
| New V=3, nominal preserve | 18 | 17 | 18 | 0 |
| New V=3.25, both modes | 36 | 36 | 36 | 15 |
| New early, exterior and low bridge | 54 | 51 | 54 | 54 |
| New farther seven, nine and V=3.25 controls | 42 | 42 | 42 | 19 |
| **New inputs** | **168** | **161** | **156** | **88** |

The extra panels are separate from primary release scoring. Four paired regressions and zero gains correspond to a 1.67 percentage point drop, within the five-point limit. The solver-time ratio was 1.80 against a ceiling of 3. All four low bridge timeouts occurred on seed 120201 at depths 1, 2, 4 and 8. Its guarded errors were below .000535, but each attempt took 6.06–7.87 seconds. The high bridge remained infeasible at six sites. Forty of its 60 joint calls exceeded budget, leaving 20 counted as support failures. Ranked used the general midpoint solver on 120 primaries and the orbit shortcut on 120.

## What changed

The true six-site optimum on the strong interior varied from .615% to 1.816% as the wider support changed relative to the scramble. The original four-site loss stayed at .06231 nats. All 30 six-site pre-cut errors improved. The median fell from 1.900% to 1.526%, still above threshold. Eleven optima already excluded success. On the remaining 19 cases both lifts missed before truncation.

At depth zero the strong-interaction prediction error fell from 1.132% to .452%. The training residual changed only from .769% to .746%. The true action error improved from 1.448% to 1.040%, leaving a gap above the .960% oracle. The target component outside the compact gate basis fell from 1.017% to .367%. This diagnostic measures a different error from the least-squares residual.

**Negative transfer at V=3.** On all 18 new change-mode probes the published controller used six active sites with eight sites of context. The new one stopped at six active sites with six sites of context. The median training residual fell from .476% to .305% while the true median pre-cut error rose from .499% to 1.071%. Across the three new seeds, joint passed 2, 1 and 3 of the six depths respectively. Published passed 6, 3 and 6 with three budget stops. At seed 709381 and depth 16, the matched six-site predictor improved pre-cut error from 1.371% to 1.106%, but the published controller reached .513% by widening context. At V=3.25 both selected 6/6 throughout and both passed all new unpadded cases.

[Matched observations](matched.csv) use a common orthonormal exterior basis and the exact occupied columns of the paired input and output. The offline polar optimum retains the output component beyond the exterior basis and agrees with the independent geometric optimum within 2e−7. The observer records the predicted target error, training residual, out-of-basis norm, true and numerical pre-cut action, post-cut action and discarded norm. The observer never supplies a target, estimate or gate to the production lift. The additional 64 predictor-only and 64 drift-only calls had identical output digests to their joint and published counterparts respectively. All are cold calls. They provide no evidence about accumulated drift.

## Geometry and grading

The two-site XX channel has duration .125. The four-site interior and six-site bridge partitions remain fixed for the primary CMI labels. The audit also checks CMI at both ends, loss and optimum at each attempted active width. Across the 108 seeded sequences the maximum fixed-geometry change was 2.06e−8, the maximum displacement change 8.87e−14 and the maximum physical spectral change 1.34e−14. The spatial Schmidt spectra of input, output and update are stored separately and can change substantially.

A `preserve` assignment requires checking the union of **every actual fitting query**, including rejected trials. The published lift reached the scramble in 45 of the nonzero-depth V=3 preservation cases across original, prior transfer and new seeds. Its drift-only control reached it on three representative probes. Those rows remain in coverage and lose the preservation label. Joint and predictor-only avoided it. The farther-out controls start at site 8, outside every realized query. Across disjoint queries the maximum physical marginal drift was 2.28e−14. Preallocation refusals did not read the proposed interval.

Each solver receives the same input tensor bytes and physical operation. Every accepted checkpoint is scored by the signed Frobenius distance to the positive reference root. The guard is conversion error plus 2e−8 and 2e−6, with a further 2e−6 for joins. A pass requires strict error below .01 including the guard and completion within budget. The two ambiguous joint results on the original V=3 series stay inconclusive. No density projection, phase or sign adjustment enters scoring.

## Cost and data lineage

All times include setup and rejected fit proposals. The four-second limit applies to solver time per exposure. Completed over-budget steps are recorded as budget stops. Independent observation and physical test preparation are recorded separately. Shared observation is charged to the first arm in each process. Cost curves are descriptive first attempts under varying load with no inference of a speedup.

| Primary cost | Published | Joint | Ranked |
|---|---:|---:|---:|
| Total solver seconds | 252.15 | 452.79 | 34.40 |
| Rejected proposal seconds included above | 35.73 | 58.52 | — |
| Observer seconds | 58.94 | 105.29 | 26.06 |
| Budget stops | 1 | 44 | 0 |
| Support failures within budget | 70 | 31 | — |
| Fit failures within budget | 19 | 19 | — |
| Memory or numerical failures | 0 | 0 | 0 |

Each primary lift screened out 20 proposals before allocating the workspace. Joint’s largest primary incoming bond, retained exterior bond, new split rank and temporary rank were 64, 64, 64 and 100. Including the extensions, the corresponding maxima were 256, 64, 128 and 256. The split cap does not truncate incoming states. None of the nine-site passes survives a strict 128 cap on both input and output dimensions. The peak recorded process footprint was 1084.1 MiB under a 2048 MiB watchdog. The matched observation adds 24.34 seconds. Among all 616 ranked calls, 281 midpoint and 160 orbit solves completed. Of 175 stopped on the initial input, 174 exceeded time and one reached a source workspace limit on a new padded V=3 control.

All fresh paired input and target digests agree exactly across the 616 exposures. All 240 primary inputs agree with the archive. On the nine-site and derived twelve-site extensions, 24 input and 132 target tensor-train digests differed from the earlier publication. The original lift's pre-cut errors agree to 2.86e−14 across all 448 replications. The new independent dense conversion checks, including spectator leakage, were below 4.60e−13.

[Independent re-exports](gauges.json) and the [follow-up audit](lineage.json) vary the process argument length to sample changes in TT-SVD rounding. They compare each input or target digest separately to both archives and require the underlying dense reference to remain unchanged. All 420 distinct (case, role, digest) entries were recovered. The maximum conversion error including spectator leakage was below 4.63e−13. This is an observer check only. It does not rerun any solver or affect a first-attempt score.

## Reproduction

The four `*.jsonl.gz` files preserve all first attempts in inventory order. [Exposure diagnostics](diagnostics.csv.gz), [clusters](clusters.csv), [matched windows](matched.csv) and [summary](summary.json) derive from these records. The `new` group refers to the earlier release's transfer inputs. The groups `fresh` and `padfresh` use the new seeds.

From the repository root, audit the archived measurements and regenerate the plot with these commands.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
d=transition_tdvp.predictor_drift_lift.scramble
python3 -B -m "$d.audit"
python3 -B -m "$d.analysis"
python3 -B -m unittest "$d.scramble_test"
python3 -B -m "$d.figure"
```

To collect new first attempts use a separate checkout. Packing replaces the local measurements. Use a new scratch directory for each campaign and retain the exact incoming snapshots through validation. The replay and held phases can be run serially. Our runs split the first and last stages into two shards with `--parts 2 --shard 0` and `--parts 2 --shard 1` and ran the two middle stages concurrently. Wall-time outcomes can change. Exact TT-SVD hashes depend on the numerical environment. The independent re-export audit reports unresolved digests separately if the same process layouts do not reproduce them.

```sh
out=$(mktemp -d)
for stage in baseline:replay validate:replay baseline:held validate:held
do
    module="$d.${stage%:*}"
    phase="${stage#*:}"
    python3 -Bu -m "$module" "$out" "$phase" || exit 1
    python3 -Bu -m "$module" "$out" "$phase" --pack || exit 1
done
python3 -Bu -m "$d.gauges"
python3 -Bu -m "$d.lineage"
python3 -Bu -m "$d.supplement"
python3 -Bu -m "$d.analysis" --write
```

Run the audit commands again after collecting.
