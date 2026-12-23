# Crossing protocol

The two compared policies are the unmodified defaults in `adaptive.py` at `33327cc9c4e3f408e7463afcfb8513d8debcef3d` and the [frozen](frozen.sha256) defaults in `scaling.py`. The original [grid](../adaptive_spatial_siip/crossing_grid.py) sets the clocks and resource limits. Each row uses one process per arm, one numerical thread and a 2 GiB high-water limit. The original interacting nine-spin baseline used the upstream runner directly, with its peak checked on completion. All other runs also poll RSS during evolution. Solver budgets exclude scoring. They are cooperative, so an in-flight operation can run past the deadline. If either interacting nine-spin run hits 1200 s under shared load, retain both original records and repeat **both** arms with 2400 s. The large interacting A probes keep their budgets of 180, 120 and 90 s. The two rotated seven-site A tests each have 180 s and the original coefficient and local-axis distribution. Use seed 7241 and held-out 197863. Record single runs here for feasibility. No headline speedup relies on these timings.

The `cross_base` and `cross_candidate` output directories denote the two solvers. The inherited directory names inside both trees use “candidate” for a physical spatial run. Their `calls.csv.gz` reports each A and B separately, including setups, solve time, work ranks and independent scoring cost. `steps.csv.gz` records every accepted physical endpoint, prefix and deterministic flip. In the candidate tree `forces.csv.gz` logs completed projected solves by call and local force index including rejected RK stages and internal Newton corrections. Only accepted states earn accuracy scores. The high-water mark before each observer call includes memory used by earlier observers. History bytes sum all sites at all accepted states including shared cores. This upper bound can exceed actual live history storage.

[The adapter](cross.py) redirects the original crossing and bridge calls to the selected module's actual `evolve` and `expose` entry points within an isolated process. The physical observer, channel order and deterministic conjugations remain unchanged. The exceptions to the default policy are the original refined tests at 5 and 7 spins, which halve the opening and join steps and use 11 instead of 9 for the critical exposure. A separate fixed-input half-mix test varies only that exposure. End-to-end bridges charge two preparations, including generator setup, and a separate replay prepares both halves independently.

The bridge comparison tests exposure 1/8 on two joined halves, with an independent four-site CMI window. It compares the spatial solver, a product-block control and a restricted-unitary fit. All spatial scores include the sign. The common guard is 0.000002 per reference plus its stated uncertainty. A join charges two guards at every step, including preparation. Negative weight is the norm of the negative part of the Hermitian component before any repair, available through nine spins.

## Crossing results

![Nine-spin active coordinates and iteration counts by spin step and bath clock](cross_motion.png)

In the five- and seven-site interacting primary runs, the worst signed distances including the guard were **0.1160%** and **0.2530%**. Peak temporary bond fell from 296 to 128 at seven sites. The rotated control and fresh nonuniform seed 197863 reached 0.2716% and 0.2585%. The new realization first entered validation after the shared solver freeze. Both A extensions to time eight pass, with guarded errors 0.1160% at five interacting sites and 0.00297% at seven uncoupled sites.

At zero coupling all trajectories passed with bond four. The largest chain, 65 sites, reached **0.05174%**, with 31.65 s for A plus B and 25.55 s for observation. The fresh baseline took 29.15 s for A plus B. These individual measurements on a shared host cannot resolve a small overhead. The exact nine-site physical reference was particularly costly in the zero-coupling run, taking 89.89 s against 2.93 s for integration.

### Interacting nine-spin case

At the original 1200 s limit the [baseline](cross_base/primary_candidate_9_0.5_0/summary.csv) completed A and 11 bath layers. The [candidate](cross_candidate/primary_candidate_9_0.5_0/summary.csv) passed in 1109.43 s, with 572.61 s for A, 536.82 s for B and 27.76 s additional observation. The raw A maximum was .00416368 at .374732. The B maximum and worst common checkpoint were .00389190. The critical layer finished at .00048065 and both final errors were below .00228. The worst guarded error was **0.41657%**. Peak drift was 7.3 × 10⁻¹⁴, the skew vanished numerically and the negative-part norm reached .000969. The [budget-matched reruns](cross_stages.csv) below used a 2400 s limit on both arms.

| Single run | A + B (s) | Solve (s) | Krylov iterations A + B | Operator calls A + B | Work rank | RSS (MiB) | Guarded peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](cross_base/extended/primary_candidate_9_0.5_0/summary.csv) | 585.99 + 485.06 | 968.45 | 6286 + 9007 | 6454 + 9232 | 720 | 383.20 | .00415653 |
| [Candidate](cross_candidate/extended/primary_candidate_9_0.5_0/summary.csv) | 528.46 + 442.84 | 860.64 | 6288 + 7789 | 6456 + 8028 | 385 | 397.83 | .00416568 |

The reruns cost 1071.05 and 971.30 s, plus 22.18 and 18.59 s of observation. Process high-water memory varies with allocations. The original candidate run used 290.39 MiB. A smaller transient bond did not reliably reduce RSS at this size.

Both methods reached stored rank 80 and 92,160 active coordinates. The candidate hit the cap by .24368. This case used the full tiled tangent for every coupled correction. Its work-rank reduction comes from staged summation. The active-coordinate reduction from local algebra in the ring does not apply here. The A iteration counts practically coincide. In B the methods also used slightly different channel paths. The baseline's last channel at .001 used the one-site path while the candidate used Newton. Iteration totals count Krylov steps only.

### Why did B miss the Sylvester tolerance?

The [baseline trace](cross_base/extended/newton.csv) reproduced all 131 misses of the relative threshold `2e-5`, each at 48 iterations. **125 were third or later Newton corrections**. Their group had median projected right-hand-side norm `1.27e-5`, against `0.0717` on first corrections. Median absolute residual fell from `1.44e-6` to `2.10e-8`, but the typical requested absolute tolerance fell much faster, to about `2.55e-10`. Hard late solves therefore often missed a stringent relative target even when the physical channel endpoint passed. The relative residual alone gives no bound on the signed root error in poorly conditioned directions.

The [candidate](cross_candidate/extended/newton.csv) spent 1,218 fewer B iterations despite taking 14 more coupled corrections. It missed the original B threshold 195 times and the adaptive threshold 97 times. The third and later group had median absolute residual `3.60e-8`. The largest B residual relative to its own source was .0468, while the largest absolute residual over all B corrections was `3.41e-6`. A had one marginal relative miss at `2.0007e-5`. No sampled Lanczos diagonal triggered the negative-curvature flag. That test cannot establish definiteness.

### Bridge controls

The signed distances in this table are fractions before the two guards, maximized over both sizes and interactions. The spatial method used the inherited numerical jump-orbit solve on the doubled MPO.

| Clock | CMI loss (nats) | Restricted optimum | Spatial, isolated | Spatial, own | Fitted lift, own | Product control, own |
|---|---:|---:|---:|---:|---:|---:|
| .001 | .00071107 | .01393279 | .00001581 | .00001587 | .01394056 | .00103196 |
| ln 2 | .34776713 | .33740104 | .00001581 | .00018950 | .33740109 | .00104910 |

The worst two-copy preparation including both margins was .00357973. In the interacting 14-site critical join the preparation charge was 23.21 s and the additional spatial solve took 18.6 ms [16.4, 23.7], median and range over three runs. [Two independent preparations](cross_candidate/pair/pair_check.csv) cost 18.79 and 16.91 s in a separate replay with identical state hashes. At fixed A input, increasing critical exposure from 9 to 11 changed the submitted roots by at most [1.16 × 10⁻⁸](cross_candidate/halfmix/halfmix.csv). Joint opening and exposure refinement kept five- and seven-site interacting peaks below 0.114% and 0.249% including the guard.

## Static capacity and motion

[The offline nine-site scan](cross_static.py) reconstructs physical principal roots at all twelve checkpoints. It obtains the physical derivative by projecting the density generator onto the eigenvectors of the root, dividing by eigenvalue sums above `1e-10`, and checking the unshifted Sylvester equation. These dense manipulations are isolated in the observer. [All relative equation residuals](cross_static/ranks.csv) are below `1e-9`. Left-to-right TT-SVD measures attainable signed error at each cap. The [per-cut scan](cross_static/cuts.csv.gz) measures both single-cut lower bounds and the component of normalized velocity orthogonal to both retained Schmidt spaces at that cut.

At 1.2, cap 40 gives **0.58178%** error on the state and **3.19024%** on its normalized derivative. One cut alone forces at least 2.44487% derivative error for a rank-40 velocity. Projecting that derivative onto the one-cut fixed-rank tangent leaves a component as large as 0.99768%. The two measures answer different questions because tangent velocities can have more than 40 singular directions. These local bounds help explain the need for temporary directions. They do not imply a necessary trajectory cap.

## Larger interacting A attempts

These are resource stops. The separate [extended observer and bath tests](reference.md) assess how much of the short prefix can be certified.

| Sites | Last accepted time | Base → candidate stored bond | Base → candidate temporary bond | Base → candidate RSS (MiB) | Candidate leading scratch (MB) |
|---:|---:|---:|---:|---:|---:|
| 17 | .024737 | 25 → 24 | 486 → 363 | 430 → 1055 | 95.93 |
| 33 | .004276 | 22 → 22 | 456 → 362 | 864 → 488 | 62.46 |
| 65 | .002470 | 23 → 23 | 209 → 170 | 902 → 490 | 96.00 |

Times are rounded to six decimals. At 17 sites the baseline hit the source guard after 30 completed coupled solves and 72.12 s. The candidate reached 33 solves and timed out at 180.47 s. Its streamed source made 12 recomputations. At a higher trial rank the real action cache alone reached an estimated 285 MB. The 96 MB source ceiling does not bound whole-process memory. Neither method advanced to the next accepted step. Both 33- and 65-site runs timed out on both methods. Rank and RSS comparisons of stopped trajectories describe observed prefixes only.

## Interrupted output and recovery

A first candidate attempt wrote directly inside the checkout. The experiment guard in this study's [driver](cross.py) rejected a low-level write-open event without a mode string as a potential read of archived data. This blocked saving the 17-site stress trace after its state dumps. [Eight original states](cross_static/interrupted_cache.csv) were recovered and scored independently, without recovering the solve counters. All eight state digests matched the successful re-recording of the prefix. The contemporaneous nine-site process was stopped because it would hit the same write block. It had logged only the first two B maxima, at .001 and .01, of 9.88332 × 10⁻⁷ and 0.000413901. Neither trial is used as a pass or a timing measurement. Both were relaunched from scratch without changing numerical code or budgets. Candidate data are staged outside the checkout so the archive-read guard can stay enabled. The baseline already wrote outside its own checkout.

## Reproduction

Use the environment from the main report. `BASE` denotes the absolute path to an untouched checkout of the reviewed SHA. `OUT` must point to a fresh output location. For the exact published layout run in a clean copy with the two crossing output directories moved aside and use the default `OUT` below. Each invocation starts separate processes for individual cases.

```sh
OUT="$PWD/transition_tdvp/scaling_adaptive_siip"
(
  cd "$BASE" || exit 1
  python3 -Bu -m transition_tdvp.adaptive_spatial_siip.crossing 9 0.5 \
    --seconds 1200 --mode primary --out "$OUT/cross_base"
  python3 -Bu "$OUT/cross.py" baseline stress_17_0.5 stress_33_0.5 stress_65_0.5 \
    primary_5_0 primary_5_0.5 primary_7_0 primary_7_0.5 primary_9_0 \
    large_17_0 large_33_0 large_65_0 long_5_0.5 long_7_0 rotated_7241 \
    refined_5_0 refined_5_0.5 refined_7_0 refined_7_0.5 halfmix pair rotated_197863
)
STAGE=$(mktemp -d)
python3 -Bu "$OUT/cross_forces.py" candidate --out "$STAGE"
```

The original baseline stopped after 11 complete bath layers in 1200.03 s. The equal-budget reruns therefore apply. The scripts detect the extended directory. The baseline rerun also records the original MINRES return values with a small instrumentation wrapper.

```sh
(cd "$BASE" && python3 -Bu "$OUT/cross_baseline_retry.py")
python3 -Bu "$OUT/cross_forces.py" candidate primary_9_0.5 --extended --out "$STAGE"
cp -R "$STAGE" "$OUT/cross_candidate"
python3 -Bu -m transition_tdvp.scaling_adaptive_siip.cross_static
python3 -Bu -m transition_tdvp.scaling_adaptive_siip.cross_audit
python3 -Bu -m transition_tdvp.scaling_adaptive_siip.cross_breakdown
python3 -Bu -m transition_tdvp.scaling_adaptive_siip.cross_motion
```

The [audit](cross_audit.py) reuses the original clock, bridge and exposure checks. It also validates the loaded modules, signed-distance inequalities, B input continuity, solver and collector provenance, source hashes, measured entries, original tolerances and adaptive tolerances. It recomputes the passed status from fresh traces. Recomputing each numerical distance itself requires a new run. Only the large interacting A probes write temporary state data, under `/private/tmp/scaling-stress-{arm}-{n}/` by default. The original split-reference scores stay in the primary comparison, including rows whose reference radius cannot certify 1%.
