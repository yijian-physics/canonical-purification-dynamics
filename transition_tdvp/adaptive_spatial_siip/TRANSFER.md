# Direct spatial transfer

The six direct tests use [the original transfer inputs and clocks](../dynamical_markov/legacy/transfer.py). The [predeclared grid](transfer_data/cases.json) also covers 22 larger transfers. Each candidate receives the same policy, a physical root MPO, a physical Liouvillian MPO, checkpoint times and a wall time limit. The elapsed time for a candidate includes input preparation, conversion, constructing the physical generator and all calls to `evolve`. Independent observation is separate.

## Six-site results

All six candidates passed, with 240 independently scored endpoints across the three repeats. All prior backends and small full-core controls also passed. The common solver was slower than the specialized prior evolution in these tests. The pump shows the largest gap. The prior pump implementation evolves Gaussian angles, whereas the spatial candidate carries the entire signed physical root.

| Case | Peak upper | Peak time | Stored / work bond | Forces | Candidate seconds, median [range] | Prior seconds | Full-core seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| SWSSB seeded | 0.000425 | 0.25 | 8 / 40 | 20 | 0.840 [0.840–0.870] | 0.031 | 0.010 |
| SWSSB pair | 0.001426 | 0.03595 | 8 / 40 | 54 | 2.415 [2.404–2.505] | 0.086 | 0.021 |
| S120 biased | 0.000096 | 0.03560 | 11 / 131 | 58 | 0.415 [0.402–0.514] | 0.284 | 0.071 |
| S120 pair | 0.000059 | 0.625 | 2 / 10 | 66 | 0.254 [0.216–0.300] | 0.156 | 0.061 |
| Pump vacuum | 0.001012 | 0.03206 | 57 / 297 | 92 | 3.442 [3.419–3.470] | 0.013 | 0.091 |
| Pump continuation | 0.000383 | 1.5 | 64 / 309 | 16 | 0.972 [0.852–1.033] | 0.003 | 0.023 |

All direct candidates used the coupled spatial action with bounded contraction tiles. The stored bond includes the supplied state before initial compression. The pump vacuum and continuation reached accepted ranks of 41 and 57 respectively. Conversion introduced at most `3.58e-14` of signed error and the vacuum opening already contributed `2.47e-5`. No direct projected solve missed the configured relative tolerance. The largest measured negative-part norm was `2.67e-5` in the vacuum case. No correction by clipping was applied. The [comparison table](transfer_data/comparison.csv) includes separate final and common-grid errors, seconds by component, normalization, residuals, generator diagnostics and observed high-water memory. The traces include retries and rank histories.

![Direct signed accuracy and median time with ranges](transfer_data/direct.png)

## Larger spatial trials

Nine of 22 primary runs completed the prescribed clocks. All nine passed. Among the remaining 13, the common guard `16 × χ³ × generator bond > 6,000,000` stopped the next source contraction. This is a workspace estimate checked before allocation. The 166 scored states include all initial states, including the one case stopped before its first force. The figures for stopped runs describe only the reached prefix.

| Family and size | Preparation | Last time | Peak upper | Outcome |
|---|---|---:|---:|---|
| SWSSB 16 | pair, iid | 1 | 0.002498, 0.000816 | both passed |
| SWSSB 16 | seeded, same start for long run | 0.3333 | 0.000821 | stopped after 17 forces |
| SWSSB 16 | edges | 0.5 | 0.000815 | stopped after 21 forces |
| S120 8 | biased, pair, fair, polarized | 1 | ≤0.003148 | all passed |
| S120 10 | biased, pair, fair | 1 | ≤0.000120 | all passed |
| S120 10 | polarized, short and both long settings | 0.01 | ≤0.007418 | stopped after two forces each |
| Pump 16 | thermal at 4, both controls | 4 | 0.005654 | stopped after one force each |
| Pump 32, 64 | thermal at 4 | 4 | 0.006587, 0.006848 | stopped after one and zero forces |
| Pump 16 | thermal at 1, regular and detuned | 1 | 0.002194, 0.000010 | stopped after one force each |
| Pump 16 | remote pair | 0.02516 | 0.000144 | stopped after nine forces |

The polarized eight-site run cost 41.30 s, including roughly 34 s in the coupled solves. It missed the inner residual target on 33 of 106 forces, with maximum relative residual `4.53e-5`, and reached the stored cap of 80. The largest signed error occurred at the supplied opening. The maximum observed process high-water mark before independent scoring among larger primary runs was 804 MiB. Source workspace, Krylov cost and growth of intermediate ranks constrain transfer.

## Exploratory resource checks

After inspecting the primary workspace stops we repeated **every incomplete case** with the same policy except for a common bond cap of 20, the old `EXTENDED` ceiling, and 60 s per trajectory. We kept the original input and charged its retraction. Three of the 13 [separate exploratory runs](transfer_data/cap20/comparison.csv) passed. They reuse the validation cases. The primary trials above remain unchanged.

- The 16-site SWSSB seeded and edge cases now reached 1 with respective upper bounds 0.000821 and 0.000815. The long seeded probe reached 1.5 out of 8. A smaller cap can prevent the next contraction from exhausting the workspace.
- The three 10-site polarized runs stopped between 0.0702 and 0.0840. Every completed force in these runs missed the inner residual tolerance. None of the partial trajectories exceeded 1% in signed distance.
- The 16-site thermal pump from 1 to 1.5 reached 0.009239 in 50.08 s. Fourteen of its 16 force solves missed the requested inner residual tolerance. The detuned case reached 1.3125 within the time limit, with upper bound 0.009887.
- For 32 and 64 sites at 4, the initial retraction cost 0.01780 and 0.03304 in Frobenius distance. The corresponding initial upper bounds of 0.01917 and 0.03386 already failed. The 64-site probe completed three forces and timed out before its first accepted step. The reference export radius there was 0.000230.

After seeing the 60 s prefixes, we allowed 150 s for every still-accurate prefix that had exactly one scheduled checkpoint left, at most once per distinct input. These [longer probes](transfer_data/extended/comparison.csv) start from scratch. The audit compares their shared prefixes against the 60 s traces. The thermal pump at 16 sites first violated 1% at the last checkpoint, 4.5, with signed error 0.010039 and upper bound 0.010075 in 82.97 s. Its duplicate control completed within 60 s and gave the same failing score. The 16-site remote pair reached 0.4375 out of 0.5 with upper bound 0.005964 and ran out of time.

After validation, we tried [cap 24 with 180 s](transfer_data/cap24/comparison.csv) for each cap-20 trajectory that completed and failed only at its final endpoint. Matching the actual input, generator and clocks byte for byte left one distinct case, the 16-site pump from 4 to 4.5. It passed with a peak signed error of 0.006010 and upper bound of **0.006046** at 4.5. The supplied rank-24 input incurred no initial truncation. The run took 76.62 s and 255 MiB, plus 1.20 s for observation. All 16 force solves missed the inner tolerance, with maximum relative residual `4.71e-5`. This result is exploratory and leaves the primary and cap-20 scores unchanged.

The exploratory cases have one timing each and some ran concurrently. Use them to assess feasibility only. The `action` column records the actual contraction implementation, even for a trial with no accepted step. `forces` counts completed calls and `interrupted_forces` counts a force whose solve hit the deadline. Component solve times exclude that interrupted solve. The total includes it.

## Inputs and verification

- **SWSSB.** The unconditioned ensemble is embedded on diagonal physical legs. The generator measures and resamples each periodic triple. Two additional terms span the seam. Spectators retain their coherences. There is no parity register. At 16 sites, an independent full-word Markov evolution supplies the square-root diagonal. The signed distance also includes the norm of the off-diagonal part of the numerical MPO.
- **S120.** Biased dimers and the remote pair start at zero. The physical dephasing generator includes both ends. The eight- and ten-site experiments add fair dimers and a polarized quench. For the quench we charge the original local channel opening to 0.01 and measure its signed error against the corresponding principal root before continuation. Both long settings run on the same clock, including 0.02. Dense reference diagonalizations are confined to the observer.
- **Fermion pump.** The vacuum benchmark starts from its supplied approximate opening at 0.001 and ends at 0.5. The continuation runs from 1 to 1.5. Each supplied six-site angle is exported once into a signed Fock-space root for the candidate. The Liouvillian includes the Jordan–Wigner prefixes. A separate Gaussian timing uses the old backend. On larger systems the five [pump controls](../loss_siip/pump_study.py) fix the input truncation and time grid. The two 16-site inputs at 4 coincide because the old tangent width only distinguished the legacy updates. These are replicate inputs for this algorithm. We add a detuned run and a remote pair. The offline observer uses independent orbital Schmidt projections and charges the square root of the sum of discarded weights.

Every accepted physical endpoint is compared directly with the matching root. Distances include the sign. The pass criterion uses the absolute Frobenius error plus the reference export radius and `2e-6`. The initial score takes the larger error of the supplied and solver-rounded states. Passing requires every checkpoint, all endpoint upper bounds strictly below 0.01 and a completed solve. Every six-site observer also measures the Frobenius norm of the negative part of the Hermitian component. A blank entry for negative weight at a larger size means it was unavailable.

The [runtime guard](transfer_runs.py) makes calls to legacy and full-core evolution, Gaussian updates and selected reference exports raise during candidate evolution. It independently counts construction of the two spatial actions. [Tests](transfer_test.py) compare periodic resets, complex coherences, jumps, signs, two contraction orders and remote-pair exports with independent controls. Deliberately dropping the fermionic string fails the dense action comparison.

## Reproduction

From the repository root, launch each trial in a fresh process. The direct comparisons alternate the candidate, the prior backend and a full core over three repeats. The full core stores a length-`4^N` operator. Use it only at six sites. The reported memory is the process high-water RSS through the numerical call. Direct comparisons share the process with their controls, so memory can include allocations from earlier runs. Scaling trials are single resource probes. The solver checks its budget between expensive calls, so a running call can exceed it. A partial trajectory never earns a pass.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
d=transition_tdvp.adaptive_spatial_siip
python3 -m "$d.transfer_runs" declare
for i in $(seq 0 5)
do
    python3 -m "$d.transfer_runs" direct "$i"
done
for i in $(seq 0 21)
do
    python3 -m "$d.transfer_runs" scale "$i"
done
python3 -m "$d.transfer_plot"
for i in $(seq 0 21)
do
    python3 -m "$d.transfer_resource" "$i"
done
for i in $(seq 0 21)
do
    python3 -m "$d.transfer_long" "$i"
done
python3 -m "$d.transfer_audit" --resources
python3 -m "$d.transfer_cap24"
python3 -m "$d.transfer_cap24" --audit
python3 -m pytest -q transition_tdvp/adaptive_spatial_siip/transfer_test.py
```

Each compressed JSON file records the case, policy, source fingerprints, trials and signed rows with times, ranks and work counters. The [audit](transfer_audit.py) checks the fresh manifest, hashes, clock coverage, endpoint bounds, solver calls, step counts, tolerances and pass decisions before building the table and plot. It also verifies that all direct methods start at the same physical error.

The `adaptive.py` SHA-256 for the primary and cap-20 trials was `39e747af15cc6c5e5987fbc7e2d965e7ca31373b7627a6717be53113451d0c58`. The [source check](sources.py) also supports the one-line list conversion in the optional exposure adapter. Transfer experiments call `evolve` exclusively, so this later edit affects none of these trajectories. The cap-24 probe uses the release code and stores its exact hashes. To verify the supplied results without rerunning experiments, use the `transfer_audit --resources` and `transfer_cap24 --audit` commands above.
