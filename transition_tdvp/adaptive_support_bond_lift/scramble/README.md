# Test B · Scrambling at fixed loss

The joint controller recovered **33 primary passes** over the current lift, all on low-loss bridges, without losing a current pass. It passed 148/150 in the original low bin, 0/30 in the middle bin and 0/60 in the high bin. Ranked S-II-P passed 240/240. The main win for joint over ranked came on the *separate* unpadded nine-site interacting example at `V=3`.

## First attempts

| Panel | Inputs | Current | Joint | Ranked |
|---|---:|---:|---:|---:|
| Seven-site strong, change | 30 | 0 | 0 | 30 |
| Seven-site early and uncoupled, change | 60 | 60 | 60 | 60 |
| Eleven-site padded, preserve | 30 | 30 | 30 | 30 |
| Low bridge, change | 30 | 25 | 30 | 30 |
| Low bridge, preserve | 30 | 0 | 28 | 30 |
| High bridge, both modes | 60 | 0 | 0 | 60 |
| **Published primary** | **240** | **115** | **148** | **240** |
| Spectator SWAP pairs | 4 | 0 | 2 | 4 |
| Unpadded nine, V=3, original seeds | 36 | 0 | 36 | 0 |
| Unpadded nine, V=3, fresh seeds | 36 | 0 | 36 | 0 |
| Unpadded nine, V=3.25, fresh seeds | 36 | 36 | 36 | 25 |
| Fresh early, padded and low bridge | 54 | 51 | 54 | 54 |
| Farther seven and nine, padded to 11 and 12 | 36 | 18 | 36 | 18 |
| Additional padded V=3.25 diagnostic | 6 | 6 | 6 | 0 |

Treat each physical preparation and seeded sequence as a cluster. The 240 exposures contain five seeds per family and mode. Depths 0, 1, 2, 4, 8 and 16 are nested, including repeated identical baselines. Results describe these inputs. The [plan](PLAN.md) specifies the representative controls. All 240 primary digests matched the published archive. Each of the 442 main and supplemental inputs had the same tensor and target digests across its solver arms. The last six diagnostic inputs are separate.

- **Support.** All 125 current primary misses exceeded 1% even at the exact four-site optimum. The six-site bridge loss was 2.4691e−6 or 0.34777 nats. On the latter, even the selected six-site optimum was 0.33740. Of 60 joint misses there, 42 exceeded the time budget first. Two of 60 low bridges exceeded 4 s (5.78 and 6.11 s) despite guarded errors near 0.000535. Both count as failures.
- **Fit.** On the strong interior the original loss stayed at 0.06231. Six-site loss ranged from 0.00989 to 0.02051. Eleven six-site optima were infeasible and 19 feasible cases missed before compression. Pre-cut errors ranged from 0.01434 to 0.02947. The primary joint failure tally prioritizes 44 time stops, followed by 29 support and 19 fit failures. No new primary failure came from the cut.
- **Unpadded interaction.** At `V=3, t=.175, p=.12`, the four-site optimum was 0.01519. The selected 6/8 fit had loss 0.00535–0.00906 and guarded error 0.00283–0.00676 across 72 inputs. Ranked timed out on all 72. The [one-point calibration](calibration.txt) found a matched example at `V=3.25, t=.01, p=0`. Motion was 0.3010, fixed loss 4.93e−6 and joint selected 6/6 on all 36 fresh inputs. Ranked had 11 time stops. All methods passed on two seeds per mode at depth 16. Between depths 0 and 16 the maximum over cuts of the Euclidean change of the zero-padded input singular-value vector was 0.442–0.584 in preserve and 0.638–0.842 in change.
- **Resources.** Primary joint selected 4/4, 4/6, 6/6 and 6/8 on 60, 25, 80 and 75 inputs respectively. It escalated from four to six on 95, screened out 20 proposals and raised 60 cut ceilings. Final split, inherited exterior and temporary rank maxima were 64, 64 and 120. Maximum compression displacement was 3.07e−5 or less. With a strict input-and-output cap at each arm's ceiling, primary current and joint fall to 55 and 148 passes respectively. Checking only outputs gives 85 and 148. The repeat and new inputs included inherited dimensions above 128 (up to 256). Enforcing 128 on inputs and outputs would retain **none** of the 36 original nine-site passes and 72/162 fresh joint passes. No input was recut.

## Preservation and scoring

All two-site scrambling gates avoid the probe and the fixed partition boundaries. Fixed windows have width four on interiors and six on bridges and SWAPs. The audit checks input and output CMI, their difference and the exact optimum. Maximum fixed-geometry drift was 2.06e−8, motion drift 8.90e−14 and spectral drift 1.34e−14 or less. Every lift stores an independent pre-cut signed error and actual-window geometry for its selected gate. Adaptive records also store geometry for every attempted width. The solver receives only the raw tensors and the XX map. The accepted path is graded at every checkpoint with `conversion + 2e−8 + 2e−6` extra margin, adding another 2e−6 on joins. There is one physical update per lift and no accumulated preparation history.

Preservation is arm-specific. The audit includes rejected numerical queries, distinguishes preallocation refusals and verifies the depth-zero physical marginal on the same queried union. On disjoint inputs the maximum residual was below 1.13e−13. In [diagnostics.csv.gz](diagnostics.csv.gz), `mode` is the original assignment, `touch` marks any actual overlap, and only `preserved=True` supports a preservation claim. At nonzero depth the following arms **lose** that claim.

- On 11 sites, 6/8 and always-wide each touched the exterior on two control inputs. The padded [8,11) scramble restores disjointness.
- On nine sites, `V=3`, joint touched [7,9) on all 30 nonzero preserve exposures, and 6/8, width-only, trigger and always-wide each on two control inputs. On the [8,12) padded control, joint passed 18/18 with guarded error 0.004841. Ranked had nine time and nine workspace stops.
- At `V=3.25`, joint avoided [7,9). The 6/8 and always-wide controls each touched it once. We added [six diagnostic replays](outer.py) on [8,12) at depths 0 and 16 with the same fresh seeds. Both wider controls passed all six with disjoint queries. Ranked timed out. This extra diagnostic does not enter the release tally.

## Cost at matched accuracy

![Test B matched cost and full ranges across depth](depth.png)

The plot describes first-attempt medians and ranges on common three-way passes in selected families. The primary inventories charged 36.0, 378.6 and 38.0 solver seconds to current, joint and ranked respectively, including 51.6 s of rejected joint proposals. Ranked used 120 orbit and 120 general midpoint exposures. Observation, including shared diagnostics allocated per call, was 37.4, 100.4 and 37.2 s. Peak process RSS across all panels was 679.4 MiB. The largest reported lift unitarity defect was below 2.21e−13.

On the 42 representative paired inputs, passes were 18 each for 4/4, current and rank-only, 24 for 6/6, 31 each for 6/8 and always-wide, 33 for the .01 trigger, 34 each for width-only and joint, and 28 for ranked. Joint recovered two low-bridge changes and one low SWAP where always-wide hit its workspace guard. After the SWAP the trigger also requested 6/8, encountered the guard and retained a bad 4/6. Joint tried 6/6 and passed. This panel establishes a support and fallback benefit. Rank adaptation added no passes over width-only here.

The independent alternating-process comparisons below give joint/comparator solver seconds, median [minimum, maximum] over three matched seeds at each depth. Smaller is faster. Host load varied. The early seven-site comparison favors always-wide at the median. The extended control demonstrates the expense of fitting across the scrambled region. Wide touched the exterior in all depth-16 timing comparisons on 11 and 9 sites.

| Family and depth | Current | Always-wide | Ranked |
|---|---:|---:|---:|
| Early 7, 0 | .412 [.254,.458] | 1.26 [1.15,1.58] | .099 [.066,.147] |
| Early 7, 16 | .417 [.264,.580] | 1.09 [.910,1.73] | .118 [.059,.130] |
| Extended 11, 0 | .178 [.150,2.14] | .020 [.019,.173] | .052 [.034,.301] |
| Extended 11, 16 | .602 [.147,.988] | .00235 [.00156,.00594] | .00349 [.00265,.00549] |
| V=3.25, 9, 0 | .672 [.504,1.01] | .474 [.389,.475] | 3 time stops |
| V=3.25, 9, 16 | .887 [.765,.948] | .668 [.588,.688] | 3 time stops |

All four timed arms in each block received byte-identical incoming tensors. On `V=3.25` only, the timing TT-SVD input hash differed from the corresponding coverage hash. The target hashes agreed. A [solver-free export check](conversion.py) varied process argument lengths and reproduced both hashes from the **same dense root** in each block. Each reconstruction error was at most 7.05e−15. Matched completed scores agreed within 1e−11. [conversion.json](conversion.json) retains the evidence.

## Replay

Run from the repository root in a clean copy. The pack steps replace this directory's archives. Use an empty work directory to preserve first attempts. Each run worker has a 2048 MiB watchdog and uses one BLAS thread. The two main shards can be started independently. The timings use one sequential driver.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
m=transition_tdvp.adaptive_support_bond_lift.scramble
out=$(mktemp -d)
python3 -Bu -m "$m".search
python3 -Bu -m "$m".baseline "$out"
python3 -m "$m".baseline "$out" --pack
python3 -Bu -m "$m".extra "$out" --parts 2 --shard 0 &
python3 -Bu -m "$m".extra "$out" --parts 2 --shard 1
wait
python3 -m "$m".extra "$out" --pack
python3 -Bu -m "$m".run run "$out" --parts 2 --shard 0 &
python3 -Bu -m "$m".run run "$out" --parts 2 --shard 1
wait
python3 -m "$m".run run "$out" --pack
python3 -Bu -m "$m".run timing "$out"
python3 -m "$m".run timing "$out" --pack
python3 -Bu -m "$m".outer "$out"
python3 -m "$m".outer "$out" --pack
python3 -Bu -m "$m".conversion
python3 -m "$m".audit
python3 -m unittest "$m".scramble_test
python3 -m "$m".analysis
```

The four main archives are `baseline` (published and repeat comparators plus SWAPs), `extra` (new comparators), `run` (joint and controls) and `timing`. `pad` contains the separate locality check. All use gzip JSON lines. [summary.json](summary.json) and [diagnostics.csv.gz](diagnostics.csv.gz) are derived and retain every failed arm. For archive-only verification use `audit` and the unit tests without running the launchers.
