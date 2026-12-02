# Pump representation limits and independent scoring

The representation study is independent of time evolution. It evaluates the known positive Gaussian root at selected physical times, never supplies a state or force to the integrator, and never changes its acceptance decisions. The root solver must still evolve the physical-site tensor from the vacuum.

## Root bond required across the transient

For each spatial cut, the doubled pure-state Slater projector gives the exact Gaussian Schmidt probabilities. The largest discarded single-cut norm is a necessary error floor at a fixed bond. The square root of the sum of cut-tail masses bounds an unrestricted TT-SVD construction. The table maximizes both quantities over twelve physical times from `1e-4` through `24`, including `.001,.01,.03,.125,.5,1,2,4,8,16`. It brackets sampled representation requirements, not continuous-time extrema or an optimal evolution scheme.

| Sites | Original, global 1e-3 | Original, global 1e-2 | Onsite gain γ=1, global 1e-3 | Onsite gain γ=1, global 1e-2 |
|---:|---:|---:|---:|---:|
| 8 | 23–24 | 13–14 | 7–10 | 4–6 |
| 12 | 30–38 | 15–18 | 7–10 | 4–6 |
| 16 | 36–43 | 17–20 | 7–10 | 4–6 |
| 24 | 40–54 | 17–25 | 7–11 | 4–6 |
| 32 | 44–65 | 18–30 | 7–11 | 4–6 |
| 64 | 50–91 | 19–38 | 7–12 | 4–6 |

The lower endpoint is necessary; the upper endpoint suffices for an unnormalized TT approximation under the cut-tail bound. Normalizing that construction changes an error δ to at most `sqrt(2δ²/(1+sqrt(1−δ²)))`, an increase of approximately δ³/8 for small δ. A real Pauli TT-SVD can preserve Hermiticity at the same ranks. Positivity, prescribed support, and a particular numerical factorization may require additional capacity. The table does not include that extra constraint cost. No crossing lies close enough to either target for this normalization correction to alter the quoted integer brackets (checked on the newly computed spectra).

Half of the 144 rows reuse the sealed [parent spatial-rank table](../offcritical_siip/results/spatial_ranks.csv). The other half fill missing sizes, startup points and `T=24`. [All clocks and cap-specific floors](results/representation_path.csv) · [Sampled rank brackets](results/representation_summary.csv)

For the original pump, the largest sampled rank requirement occurs mostly at `t=2–8`, rather than at startup. An eight-site rank-16 trajectory therefore cannot meet a `1e-3` target over the whole path, even if its force and integrator are perfect. Conversely, a very-early stall at adequate initial rank should not be blamed on the later representation floor. At sixteen original sites a `1e-2` comparison should provide roughly bond 20 or larger, and at thirty-two sites roughly bond 30 or larger. A work bond is not a physical root-representation limit: its need comes from force/source compression and intermediate additions and must be tested separately.

With independent onsite gain, root bond sixteen provides useful headroom at all sampled sizes through sixty-four sites for a `1e-3` target. Failure of those numerical paths at this capacity cannot be attributed solely to the instantaneous Gaussian root's spatial rank. It can still reflect the route taken by the numerical root, temporary force representation, support conditioning, accumulation of integration error, or compression controls.

## Independent observer with adjustable resolution

`representation.score(x,t,gamma,target)` compares the signed numerical root to an independently constructed Gaussian Schmidt MPO. It starts at observer bond 16 for positive onsite gain and 32 for the original pump, then doubles the observer bond until the reference error radius is at most one tenth of the target, or the interval already proves a miss. The default maximum is 256. Reaching that maximum or a time budget returns the actual interval and `resolved=False`; it does not fabricate a pass. The radius is a binary64 evaluation of a Schmidt truncation bound, not an arithmetic enclosure. All physical evolution and observer costs should be reported separately.

The reference is intentionally left unnormalized when evaluating the interval. If its export radius is `r`, the actual signed error lies between `max(0,||x−reference||−r)` and `||x−reference||+r`. This preserves the sign of the canonical root; replacing `x` by `−x` is detected as a large error. The observer caches at most two reference roots and does not cache an evolved density trajectory.

A small cold-cache timing probe used independently compressed reference roots as test inputs, **not numerical trajectories**:

| Model, physical time | Sites | Observer bond used | Reference radius | Score time |
|---|---:|---:|---:|---:|
| γ=1, t=1 | 16 | 32 | 6.93e-7 | 0.11 s |
| γ=1, t=1 | 32 | 32 | 1.13e-6 | 0.31 s |
| γ=1, t=1 | 64 | 32 | 1.69e-6 | 1.02 s |
| Original, t=4 | 16 | 128 | 8.44e-6 | 0.56 s |
| Original, t=4 | 32 | 128 | 7.62e-5 | 2.30 s |

A fixed observer bond can obscure a successful original-model path. Increasing only the observer bond resolves that measurement ambiguity without changing the trajectory. The original thirty-two-site strict observer is itself relatively expensive, so reporting its cost as force-solver cost would misidentify the bottleneck. [Probe settings and intervals](results/representation_observer.csv)

## Actual worst numerical states versus same-bond capacity

`--snapshots` reads the retained worst state of every available new trajectory. It checks its time, physical size, actual bond and recorded maximum against the immutable journal, then constructs a separate reference approximation at that same bond. The construction is never used as an evolved state. The following comparisons are at the actual worst accepted endpoint of each run:

| Run | Bond | Worst time | Evolved signed interval | Reference cut floor | Attainable normalized reference bound |
|---|---:|---:|---:|---:|---:|
| Original N8, support preserved | 32 | 2.7403 | [8.811e-4,8.912e-4] | 3.024e-4 | 3.922e-4 |
| Original N12, support omitted | 24 | 7.1833 | [.006207,.008185] | .001120 | .001806 |
| Original N16 | 32 | 5.2854 | [.006379,.006719] | .001302 | .002922 |
| Original N32 | 32 | 9.8738 | [.015984,.017809] | .002042 | .007572 |
| Onsite-gain N16 | 24 | 1.3423 | [.0003356,.0005235] | 1.315e-6 | 3.985e-6 |
| Onsite-gain N32, cap16 | 16 | 1.3732 | [.001723,.001997] | 3.191e-5 | .0001372 |
| Onsite-gain N32, cap24 | 24 | 2.2228 | [.0006469,.0008431] | 1.597e-6 | 7.413e-6 |

The original N32 cap32 run misses `1e-2` even though a same-bond root at its worst time has a constructive error below that target. The onsite-gain N32 cap16 run similarly misses `1e-3` despite a same-bond reference approximation below `1.4e-4`. These are direct examples of numerical error beyond an unavoidable same-bond representation floor. Raising the latter storage ceiling to 24 reaches the target while leaving substantial room between trajectory error and the reference compression error.

The table compares existence of a good same-bond approximation with the root actually reached by evolution; it is not an additive decomposition of total error. The reference upper bound allows a particular unrestricted spatial construction and does not prove that any chosen TDVP path can reach it at equal work. Work tensors, force conditioning and time discretization remain separate numerical choices. [All current worst-snapshot comparisons](results/representation_vs_evolution.csv)

## Final larger-size follow-up and audit

The hybrid-predictor N32 onsite-gain path reaches `T=24` below `1e-3`. At its recorded worst endpoint `t=2.20369`, its signed interval is `[.0006454,.0008427]`, versus a same-bond24 attainable reference bound `7.445e-6`. The successful original N32 bond44 path reaches `T=24` below `1e-2`; at its recorded worst endpoint `t=10.49183`, its interval is `[.007850,.009635]`, compared with an attainable same-bond bound `.002807` and cut floor `.0008214`.

The preceding original N32 bond40 path had an original peak interval crossing `1e-2`. A separate refinement of only its saved worst endpoint `t=9.27219`, using observer bond256, gives `[.0101330648,.0101432856]` with reference radius `5.11e-6`. This confirms a real miss at that endpoint. The refinement is archived as a checkpoint diagnostic; it does not modify or replace the original whole-path scores. [Refined checkpoint](results/verification_refined_pruned_n32_g0.json)

`verify.py` validates all recorded configurations, accepted clock ordering, rejected-state clocks, full score coverage, reported peaks, call counts and cumulative timing. It checks exact inherited prefixes and preserved physical times for cold continuations. Only the worst and terminal snapshots are independently rescored, using the recorded observer bond to reproduce the original intervals; intermediate snapshots are not repeatedly rescored. [Audit summary](results/verification.json) · [Independent snapshot checks](results/verification_snapshots.csv)

## Reproduction

From the repository root:

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m transition_tdvp.pump_scaling.representation --ranks
python3 -m transition_tdvp.pump_scaling.representation --snapshots
python3 -m pytest -q transition_tdvp/pump_scaling/representation_test.py
python3 -m transition_tdvp.pump_scaling.verify
```

The three focused observer tests check interval containment against a separately assembled dense reference, rejection of an opposite global sign, and an unresolved result when the observer bond is deliberately restricted. Rank-tail formulas and the Gaussian export are inherited from already tested parent modules.
