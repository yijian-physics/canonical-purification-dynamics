# Test A · Isolated XX probes

[Design](PLAN.md) · [Replay and schema](REPLAY.md) · [Calls](calls.jsonl.gz) · [Scores](scores.csv.gz) · [Audited totals](summary.json)

Joint adaptation passed **397 of 576** primary cases, gaining 146 with zero regressions over the current lift. It retained **68 of 68** low-loss passes. On the 72 new interacting inputs it gained 34 with zero regressions. Joint and always-wide passed exactly the same primary and fresh inputs. Joint used less rank on many probes, but incurred greater aggregate solver time on the 384-case control panel. Evidence for a speed benefit requires the separately timed early panel.

![Charged costs, residual trigger errors, widths and new ranks at each preparation time](isolated.png)

## First attempts

All methods used the same submitted tensors within a case. A pass requires every signed distance plus the full reference margin below .01 and completion within the designated budget. Classes always use the four-site CMI loss in nats. Ranked results below are new measurements. The earlier 515/576 is an archive result.

| Panel | Cases | Current | Joint | Ranked | Ranked time stops |
|---|---:|---:|---:|---:|---:|
| Main N=5 | 192 | 137 | 137 | 192 | 0 |
| Main N=7 | 192 | 58 | 144 | 192 | 0 |
| Main N=9 | 192 | 56 | 116 | 122 | 66 |
| All main | 576 | 251 | 397 | 506 | 66 |
| Low-loss main subset | 68 | 68 | 68 | 68 | 0 |
| High-loss extension | 12 | 0 | 0 | 12 | 0 |
| Strong field | 64 | 40 | 64 | 62 | 2 |
| Transients | 2 | 2 | 2 | 2 | 0 |
| Unpadded joins | 20 | 10 | 10 | 20 | 0 |
| First rotation set | 48 | 48 | 48 | 48 | 0 |
| Subsequent rotations | 36 | 36 | 36 | 36 | 0 |
| Fresh N=7 | 36 | 2 | 22 | 36 | 0 |
| Fresh N=9 | 36 | 2 | 16 | 22 | 11 |

Ranked used orbit propagation for all 20 joins. Elsewhere 731 projected midpoint calls completed, with four accuracy misses in the main panel and three in the fresh panel. Another 79 stopped on time. On the 384 main seven- and nine-site inputs joint won 16, all against ranked time stops, and lost 70. Concurrency affects stops and timings.

The fresh grid changes physical parameters. Motion ranged from .054 to .199 and flip overlap from .393 to .901, so all 72 met both thresholds. Peak input Schmidt entropy ranged from .593 to 1.411 nats. The maximum over cuts of the input rank required for a 1% tail ranged from 6 to 125, with median 19. Joint passed 21/36 direct and 17/36 rotated inputs, versus 2/36 in each group for current. The alternating subsets use different parameters and cannot estimate a rotation effect. Joint missed 28 because the chosen support was insufficient and six at the fit. The older current implementation stopped at SVD nonconvergence on input 828. Joint also missed that case, whose six-site optimum was .02131.

## Separating space from compression

The 384 control cases include all N=7 and N=9 main probes. The first two numerical columns count guarded exact-input successes at the selected window's optimum and at the proposed action before splitting. The final score uses the normalized split result. The last column sums measured solver seconds under concurrent load, including all rejected work. For N=7 the single 6/6 execution also supplies the clipped 6/8 result.

| Arm | Feasible | Pre-cut | Passed | Proposals | Seconds |
|---|---:|---:|---:|---:|---:|
| 4/4, cap 32 | 117 | 94 | 94 | 384 | 59.20 |
| Current 4/6, cap 32 | 117 | 114 | 114 | 384 | 72.90 |
| Rank only at 4/6 | 117 | 114 | 114 | 384 | 87.87 |
| 6/6, cap 32 | 274 | 244 | 224 | 384 | 97.68 |
| 6/8, cap 32 | 274 | 260 | 239 | 384 | 154.84 |
| Residual trigger, cap 32 | 273 | 256 | 235 | 650 | 175.51 |
| Width only, cap 32 | 274 | 260 | 239 | 580 | 188.31 |
| Joint | 274 | 260 | 260 | 580 | 199.99 |
| 6/8, cap 128 | 274 | 260 | 260 | 384 | 166.32 |

- **Fitting context.** The longer halo recovered 20 passes at width four and 15 at width six without losing any. The fixed 6/6 trial at N=7 gave 157 feasible, 144 pre-cut and 136 post-cut. The fixed 6/8 trial at N=9 gave 117, 116 and 103. These reproduce the pilot.
- **Gate support.** At adaptive rank, joint gained 146 over fixed 4/6. Across all 576 main inputs the current arm's 325 misses included 317 four-site infeasibilities. Joint reduced the corresponding support misses to 160. Nineteen further misses were failures to realize a feasible action. None was caused by splitting.
- **Bond dimension.** Holding the chosen gates fixed, joint recovered all 21 width-only compression losses. For the 21 fixed 6/8 compression losses, at least one exact target cut had a discarded norm ≥.01 in 16, 5, 1, 0 and 0 cases at ranks 32, 48, 64, 80 and 128. This is a necessary single-cut test. It does not bound the total error from an approximate gate followed by several cuts.
- **Remaining limits.** In the high-loss extension nine inputs admit a six-site unitary. All nine fitted actions failed before splitting, even with the largest ceiling. See the [projected target measurements](../interior.json). Three 14-site joins rejected a proposed 6/8 fit at the workspace screen and retained 6/6.

## Cost and diagnostics

Joint selected 4/4, 4/6, 6/6 and 6/8 on 15, 21, 200 and 148 of the main 384. Of these, 180 required multiple proposals. The rejected proposals cost 46.24 s. Compared with always-wide, the largest new bond decreased in 130 cases, stayed equal in 221 and rose in 33. Its median fell from 64 to 48. The maximum primary joint unitary defect was below 1.0×10⁻¹³.

The .01 trigger widened 266 times, rescued 121 cases, missed four potential rescues and never widened an already passing four-site input. For detecting a guarded 4/6 pre-cut failure, the empirical ROC areas were .99994 for residual, .888 for context disagreement, .556 for leakage and .940 for either marginal defect. At 6/6 residual gave .956, either marginal .980 and projected norm deficit .990. The 6/6 to 6/8 action difference gave .935 on 143 escalations only. These descriptive statistics do not independently validate a threshold. In particular, the trigger still missed four despite excellent ordering.

The maximum stored bond on the main panel was 256 for both current and joint because of the supplied inputs. Peak inherited exterior, new split, output and temporary split ranks were respectively 64, 32, 64, 128 for current and 16, 128, 128, 256 for joint. Requiring the output to meet each arm's local ceiling reduces current to 222/576 and leaves joint at 397/576. Requiring both ends reduces them to 186 and 320. A common whole-state ceiling of 32 at both ends gives 186 and 206.

The archive contains 5,526 charged calls. The alternative SVD driver was used four times, for 4/4 on input 101 and for 4/4, rank-only and trigger on input 828. No joint fit required it. Peak process RSS was 1,002.75 MiB. Independent input generation took 229.79 s and observation 423.71 s across workers, excluding the separate exterior profile reconstructions.

## Integrity of the input copies

All 758 published input digests matched. All 830 baseline and validation copies matched. An additional offline reconstruction for exterior bond reporting gave different byte digests on 232 nine-site inputs. Eight input shape profiles differed and seven still differed after moving the center. We retained that observer run as `profile_initial` (111.95 s) and reconstructed the catalog independently with digest checks (79.86 s). Every `profile` used for the rank audit matches the corresponding submitted input digest. No solver used either extra copy. This shows why preserving the numerical preparation environment matters for bitwise replay. The cause of the initial observer discrepancy is unresolved.
