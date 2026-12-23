# Unchanged algorithms and drift diagnostics

The five fresh baseline reproductions in [old/summary.csv](data/old/summary.csv) use the reviewed worker. Every common accepted output matches the archived tensor hash, and every available common signed error matches numerically. For the 11-spin short policy the archived first attempt ended after 26 outputs, so the last three tensor hashes were checked against the fourth archived attempt. The fresh 29-event run passes with a guarded peak of 0.72248%.

## The first drift precedes the first miss

At nine spins, 75 sweeps and bath probability 0.0000075, define onset descriptively as the first of eight consecutive accepted events above a given raw error. This is a diagnostic computed after the run. Grading still uses every guarded output, including input and conversion.

| Coupling | Policy | Onset above 0.001% | Onset above 0.1% | First miss or stop | Guarded peak | CPU / wall s |
|---|---|---:|---:|---|---:|---:|
| 0 | Lift tail1500 | 2 | 18 | Miss 221 | 1.49261% | 0.77 / 0.78 |
| 0 | S-II-P published | 7 | 22 | Miss 228 | 1.43402% | 129.85 / 130.96 |
| 0.5 | Lift tail1500 | 1 | 1 | Miss 162 | 1.54474% | 11.30 / 11.37 |
| 0.5 | S-II-P published | 1 | 1 | Reject 56 | 0.88624% through 55 | 90.94 / 91.59 |

The [interacting timing pilot](data/old/pilot.json) scales measured solver wall time through 10 and 26 events linearly to 374, adding setup once. The estimates grew from 120 to 424 seconds. Including the first 55 puts the estimate at 595 seconds. We allowed 1,200 seconds on both couplings and both methods. The reviewed timeout at 26 became a numerical rejection in the longer attempt. There is no accepted error for event 56 or later.

### Where the error enters

[Stage replays](data/old/replay.csv) use the same incoming tensors as the timed trajectories, then repeat each selected event independently on the true incoming root. The actual-state replay matches each accepted output by digest. All numbers below are *raw fractions*, before grading allowances.

- At zero coupling, lift event 2 has a true root step of 2.75e-5. The target predictor already misses by 2.01e-5. The three-site optimum is 2.46e-5, the fitted unitary gives 2.59e-5 and the compressed state 2.56e-5. By event 17 the exact-input optimum is 7.34e-4 compared with a true step of 7.68e-4. A better fit in this same window has little room to recover the signal.
- At zero coupling, S-II-P event 7 brings the global error to 1.39e-6 after the projected update and 2.15e-6 after trimming that update. Retraction raises it to 8.06e-5. Replaying from the exact input gives essentially the same final error. The loss occurs even with an accurate projected correction.
- At coupling 0.5, lift conversion alone contributes 1.019e-3. On exact input at event 1, the fitted error is 1.70e-6 and compression raises it to 8.22e-4. At event 162, the actual fit has global error 0.0099704. The subsequent split moves the state by 0.0008340 and takes the error to 0.0100046. These norms do not add linearly.
- At coupling 0.5, the first S-II-P input cut moves the state by 1.47e-3 against a true step of 2.51e-5. The kick at 55 displaces the state by 6.97e-4 during splitting and leaves a maximum bond of 246. The next bath cuts to 128 with displacement 0.012478, triggering the original numerical safety guard despite a local check of 5.30e-8. The rejected candidate would have had raw error 0.015315. Even the separate exact-input trial rejects, with candidate error 0.014120.
- Kick compression also contributes at zero coupling. The exact kick at 25 preserves the incoming global error. Splitting then displaces the lift by 1.16e-4 and S-II-P by 6.35e-4. The resulting global errors are 0.001906 and 0.001753, respectively.

For a bath, the same-input target is the principal root after applying the channel to the actual incoming density. For a kick it is the exact conjugation of the actual signed root. The column `same` measures distance to this target and `inherited` measures its distance to the reference. The column `global_error` always uses the physical reference. The `shift` column measures movement since the preceding stage, starting at the supplied incoming root. The `floor` is the optimum over all window unitaries against the global target for that row's input. It includes accumulated displacement on actual input. Predictor changes in the retained exterior basis are expanded back into the full tensor with untouched exterior components preserved. The uncompressed fitted state is obtained by applying the selected unitary to the full window. The projected stages record the returned solver correction before the explicit incremental trim, followed by the trim and root retraction. The exact-input experiment supplies a TT-SVD of the reference and bypasses the lift's launch compression to within 1e-10. Rejected intermediates are explicitly labeled. None of these diagnostics enters a timed trajectory.

## Strong companion

All four fresh [75-sweep strong runs](data/strongold/summary.csv) return 374 outputs. Published S-II-P passes with guarded peaks of 0.50099% and 0.28813% at couplings 0 and 0.5. The lift misses event 2 for both. Later diagnostic peaks are 58.00964% at event 15 and 30.27090% at event 7.

The longest reviewed nine-spin strong comparison had 20 sweeps. Its shorter horizon changes one lift decision. At coupling zero both lift trajectories agree through event 45. At event 46 the identical input gives a fit trigger of 9.8804e-6. The inherited threshold is the number 0.0008 divided by the total bath count and clipped to [5e-6, 4e-5]. With 80 baths the threshold is 1e-5 and the algorithm keeps width five. With 300 baths the threshold is 5e-6 and it expands to six. The new experiment starts fresh and uses the full horizon throughout.

## Spatial fallback and reproducibility

The [streaming plan](data/streaming_plan.json) applies when one complex128 physical matrix exceeds 8 MiB. For these sizes the method uses the reviewed spatial tensor implementation unchanged. The lift uses tail1500. S-II-P uses short for maximum bath probability below 0.04 and published otherwise. All use the same 0.001 kick budget. This conservative fallback does not apply the two-block residual algorithm to larger systems. It tests the inherited spatial performance beyond the two-block workspace limit.

The process limit was 2,050 MiB RSS. Streaming allowed 480 seconds of measured solver wall time at 11 spins and 200 seconds above 11. The inherited lift checks its storage threshold before proposing the next event. A stored bond above 256 can therefore appear on the last accepted output. The original workers also check the time limit at operation boundaries, with an additional timer inside S-II-P. Slight overruns appear in the charged times. The 1,200-second budget applies to the separate fresh baseline reproductions and to the nine-spin strong companion. Traces include failed attempts. Offline measurement, snapshots, preparation and reference construction do not enter solver costs.

### What carries over

The [streaming table](data/stream/summary.csv) includes all 32 primary runs and their individual repeats. All accepted outputs have independent grades. The weak lift passes every tested size, including guarded peaks of 0.07620% at 63 spins and zero coupling and 0.56366% at 13 interacting spins. The strong lift first misses at event 2 on every streaming size and later hits the storage threshold. For strong S-II-P, 47 spins at zero coupling pass at 0.50274%, as do 11 interacting spins at 0.45724%. At 63 spins the first miss is event 11, followed by a time stop after event 17. At 13 interacting spins S-II-P ends within tolerance through 22 weak and 25 strong outputs before separate 200-second stops. The remaining outputs have no numerical grades.

On the 11-spin interacting weak test, short S-II-P was first replayed with a 1,200-second limit and finished in 237.83 seconds. The first two streaming trials, with other jobs running, stopped after 24 and 25 accepted events under a 480-second limit. Their measured wall times were 480.09 and 484.89 seconds. A third 480-second attempt under lighter load completed in 155.46 seconds (153.57 CPU seconds). Every accepted hash in all three attempts matches the completed longer-budget run. The changed limit and machine load should be kept in view when interpreting timings.

The completed streaming repetitions below have identical output hashes across all three fresh processes for each policy. Times are CPU seconds, with median and range. Each successful pair on the weak schedule alternates run order. Wall time and peak memory for each process are in the [streaming table](data/stream/summary.csv).

| Spins | Coupling | Bath | Policy | Median CPU s | Range |
|---:|---:|---|---|---:|---:|
| 11 | 0 | Weak | Lift tail1500 | 0.087 | 0.049–0.105 |
| 11 | 0 | Weak | S-II-P short | 3.455 | 1.792–3.692 |
| 11 | 0.5 | Strong | S-II-P published | 96.594 | 62.415–102.762 |
| 13 | 0.5 | Weak | Lift tail1500 | 1.848 | 1.118–1.904 |
| 47 | 0 | Strong | S-II-P published | 31.192 | 23.056–31.311 |
| 63 | 0 | Weak | Lift tail1500 | 0.473 | 0.317–0.489 |
| 63 | 0 | Weak | S-II-P short | 57.145 | 37.321–57.829 |

### Checking saved data

From the repository root, the following commands read archived traces and tables. They do not require scratch roots.

```sh
export SCALE_OUT="$PWD/transition_tdvp/residual_adaptive/data"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mod=transition_tdvp.residual_adaptive
python3 -Bm "$mod.old_score" check
python3 -Bm "$mod.old_replay" check
python3 -Bm "$mod.old_grade" check
python3 -Bm "$mod.old_strong" check
```

### Running from scratch

Use the fresh scratch and output directories in [the main reproduction procedure](REPRODUCE.md). Generate the independent reference and observer files there. Keep the same `SCALE_OUT`, `DRIVE_WORK`, thread variables and module name throughout. Freeze each plan once in a new directory before execution. The main plan embeds the streaming plan. The strong companion has its own plan. Every task starts in a fresh interpreter.

```sh
python3 -Bm "$mod.old_stream" freeze
python3 -Bm "$mod.old_strong" freeze
python3 -Bm "$mod.old_run"
python3 -Bm "$mod.old_score"
python3 -Bm "$mod.old_replay"
python3 -Bm "$mod.old_strong"
python3 -Bm "$mod.old_strong" tables
python3 -Bm "$mod.old_stream"
python3 -Bm "$mod.old_grade"
python3 -Bm "$mod.old_stream" 11bweak:2 11bweak:3 13dweak-tail1500:2 13dweak-tail1500:3 11dweak-short:2 11dweak-short:3
python3 -Bm "$mod.old_stream" 47bhalf-published:2 47bhalf-published:3 63bweak:2 63bweak:3 11dhalf-published:2 11dhalf-published:3
python3 -Bm "$mod.old_grade" ready
python3 -Bm "$mod.old_grade" tables
```

Streaming jobs can also be selected individually, for example `11dhalf-published`, or by physical schedule, for example `11bweak`. A suffix such as `:2` selects a fresh repetition, reversing the pair order on even repetitions. The grade command `old_grade ready` scores completed runs. Rebuild the streaming summary with `old_grade tables` after all primary jobs. Repeated outputs share a grade only when every tensor digest and the reference hash match. Keep solver scratch states until grading and the offline replays have completed. Only the compact histories and tables belong in the archive.
