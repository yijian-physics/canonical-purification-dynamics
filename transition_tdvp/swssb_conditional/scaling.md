# Large-ring SWSSB measurements

At absorbing rate .05 a changing uniform-odd state reaches **1% peak global signed-root error through time 8 on 32 sites**, using an empirically chosen two-stage window and bond. Continuing the same lift gives a resolved crossing between the time-8.25 and time-8.5 observations. At 64, 128 and 256 sites, proper windows reach 1% through time 1.

The test reaches 32, 64, 128 and 256 physical sites. Each size has complete trajectories from both preparations at all six rates. A zero-buffer lift at bond four fails both global targets on every changing distribution in this sweep, including all three absorbing rates. The uniform odd state at pure scrambling is exactly stationary. The general conditional lift, using a three-site support and bond two, keeps its signed root through time 64 at every tested size. Independently randomized even defect pairs evolve at the same pure-scrambling rate and expose a substantial zero-buffer error. [Fixed-window evolution and stopping times](results/scaling_summary.csv) · [Global signed scores](results/scaling_signed_summary.csv)

![Signed trajectories at 32 sites and independently measured lower bounds through 256 sites](scaling.png)

The left panel follows the radius-three lift, the staged lift with its time-12 continuation, and bond-32 S-II-P on the same changing uniform-odd absorbing state at rate .05. The shaded intervals reflect sampling uncertainty. The right panel shows the total-defect lower bounds for the zero-buffer cap-four runs and block-parity lower bounds for the cap-12 runs with two buffer sites per side. Values above .01 reject the target.

## Physical checks without an exponential observer

For every size, rate and preparation, 32,768 independent continuous-time classical histories give the full histogram of the defect count at each observation time. Each interval draws a Poisson number of events of mean $N\Delta t$, then picks a uniform center for each event. With probability $1-\alpha$, the left site receives the XOR of the left and center populations, and the center clears. Otherwise an odd triple is scrambled over four odd words, a nonzero even triple over three even words, and 000 stays fixed. The sampler uses continuous event statistics independently of the tensor trajectory and its product formula. The generator and the sampler agree on exact six-site population benchmarks for both preparations. [Sampler](scaling_mc.c) · [Tests](scaling_test.py)

Let $P_k$ and $Q_k$ be the physical and computed probabilities of observing exactly $k$ defects. Contracting the squared signed MPS yields $Q_k$ deterministically by adding left transfer environments for each defect count. Cauchy–Schwarz on the configurations at fixed $k$ gives

$$
  \|X-\sqrt p\|_2 \;\geq\; \|\sqrt Q-\sqrt P\|_2 .
$$

Each bin has a binomial Clopper–Pearson interval. Summing squared distances from $\sqrt{Q_k}$ to these intervals gives a statistical lower bound. We also apply the same construction to the two sides of every count threshold and retain the largest bound. The per-clock error probability is at most $10^{-9}$ over all bins and thresholds combined. The Monte Carlo records are shared across numerical profiles. A small witness leaves the true global error unresolved. The recorded status uses global scores for the stationary cases and lower bounds for rejected runs. [Observer code](scaling_observer.py) · [Outcome ledger](results/scaling_summary.csv)

The table shows the largest count-based lower bound through time 8 for a buffer of zero, bond four and maximum step 0.5. Each cell lists 32, 64, 128 and 256 sites in that order. The nonmonotonic rows are possible because the one measured distribution need only reveal some of the full-state discrepancy.

| Rate | Uniform odd | Random even defect pairs |
|---:|---|---|
| .05 | .095, .159, .259, .398 | 1.134, .845, .402, .324 |
| .15 | .077, .060, .041, .037 | .580, .303, .139, .307 |
| .30 | .073, .051, .033, .064 | .346, .168, .162, .254 |
| .44 | .267, .202, .113, .066 | .321, .178, .176, .263 |
| .80 | .376, .396, .438, .511 | .075, .109, .156, .219 |
| 1.0 | Exact stationary control | .080, .107, .151, .219 |

A stronger observer counts how many disjoint blocks of 2, 4, 8 or 16 sites have odd parity, with two offsets at each scale. Both the measured histogram and the Born-TT transfer include the periodic seam. At rate .05 and buffer two on each side, bond 12, the total-defect witness was zero at 64, 128 and 256 sites. The block witnesses give **0.01081, 0.01061 and 0.01822**, respectively, independently rejecting both accuracy targets. The first two use 65,536 classical paths; the last uses 262,144 paths and retains the earlier 65,536-path result of .00934. All eight block and offset choices share the per-clock risk budget. [Observer](scaling_blocks.py) · [64 sites](results/scaling_blocks_cond-n64a0.05uniformb2c12h0.25.json) · [128 sites](results/scaling_blocks_cond-n128a0.05uniformb2c12h0.25.json) · [256 sites](results/scaling_blocks_cond-n256a0.05uniformb2c12h0.25_m262144.json)

At rate .05 both preparations also ran to time 32 at all four sizes. At the final time the uniform-odd lower bounds are 1.304, 1.322, 1.260 and 1.070. At 256 sites a nonstationary trajectory with these controls costs roughly 21 CPU seconds to time 32. These costs apply to a failed profile. The journals time integration and scoring separately. Independent Poisson sampling runs in its own process. The fresh-process high-water RSS includes imports and any earlier count contractions in that process. [Absorbing 256-site odd trajectory](results/scaling_n256_a0.05_uniform_b0_c4_h0.5_t32.json) · [256-site even-pair control](results/scaling_n256_a0.05_pairs_b0_c4_h0.5_t32.json)

At rate 1, each local scrambling channel fixes the uniform-odd physical law. The conditional gate becomes identity on every occupied sector. Identical rotations were counted in the regular sweep, with no model-specific return at initialization. We compare the resulting signed tensors with the exact initial root by QR on their difference at *every numerical endpoint*. At time horizon 64, cap two, buffer zero and maximum step one, peak errors are $9.7\times10^{-15}, 2.2\times10^{-14}, 5.0\times10^{-14}, 8.8\times10^{-14}$ across the four sizes. CPU times in a single process per run are 1.11, 2.28, 4.79 and 9.63 s, with peak RSS around 79 MiB. This gives a fixed-accuracy positive control for the active endpoint and measures the cost of checking identity rotations. [Largest stationary control](results/scaling_n256_a1_uniform_b0_c2_h1_t64.json)

## A global signed observer

A separate TT evolves the *linear population* with forward/backward sweeps of the exact local stochastic matrices and conserved-parity compression. This is an offline continuous-time reference approximation used to test the lift. The lift itself receives only its current root. The population TT can have small negative probabilities after truncation. The implemented positive reference distribution normalizes the two positive parts of the child prefix weights at every site. Its score receipts count the material repairs along sampled paths. We check sensitivity to the population bond, time step and sample size. [Linear reference and sampler](scaling_reference.py)

Let $q=X^2$ be the Born law of the current signed TT and $p$ the normalized reference law. Draw equally many independent configurations from $q$ and $p$ and compute both laws, and the sign of $X$, along each path. The sample mean of

$$
 \frac{\big(\mathrm{sign}(X)\sqrt q-\sqrt p\big)^2}{(p+q)/2}
$$

estimates the **squared full signed error**. The integrand is bounded by four, uses natural or folded storage as needed, and retains wrong-sign branches. The journals give the two-stratum sampling standard error of the squared score and the square roots of its two-standard-error endpoints. Those endpoints describe sampling scatter. The reference error is a separate sensitivity measurement. A further sampler counts negative Born mass; any negative mass $w_-$ implies global signed error of at least $\sqrt{w_-}$ for *every* nonnegative physical target. [Scoring saved tensors](scaling_fit_score.py) · [Independent sign witness](scaling_sign.py)

On twelve sites an independent check enumerates the full signed amplitude and exact master-equation population at all eight clocks for rates .05 and .80 and both preparations. The population cap-32, step-.0625 positive reference differs from the exact root by at most .000720. Thirty of 32 enumerated scores against the population-TT root lie inside the empirical sampling interval. At time 8, for example, the exact and sampled signed errors are .22795 and .22845 for absorbing even pairs, and .09173 and .09262 for active uniform odd. [Finite-system calibration](results/scaling_validation_n12.json)

At rate .05 and 32 sites, the radius-three moving-cut lift at stored bond 16, maximum step .25, has signed errors near .000334 at .125, .00256 at .5, .00423 at 1, .00813 at 2, .0300 at 4 and .0500 at 8 against population bond 32 and maximum step .03125. Against population bond 48 at the same step its final error is .0494. The count-law witness for this run peaks at .00478 and leaves the 1% target unresolved on its own. For the independent-pair preparation at the same rate, bond and radius, the sampled negative Born mass alone gives a global error lower bound .145 by time 4. This sign test detects canonical-gauge drift independently of the population observer. [Radius-three odd lift](results/scaling_score_cond-n32a0.05uniformb3c16h0.25_cond-p32a0.05uniformc32h0.03125.json) · [Even-pair sign](results/scaling_sign_cond-n32a0.05pairsb3c16h0.25.json)

The N32 radius-three/bond-16 lift also ran separately to time 2 with **every integration endpoint** scored. The largest empirical error was .008205 and the two-standard-error upper endpoint was .008295. This changing absorbing trajectory reaches the 1% target through the early transient in 7.41 CPU seconds and 88.1 MiB peak RSS including the observer. By time 8 the same profile exceeds the target. On 64 sites at rate .05, widening to radius two, cap 12 and step .25 gives time-8 error estimates .10269 and .10276 against population caps 32 and 48 at step .0625. The independent parity-block witness also rejects this 64-site profile. [N32 early trajectory](results/scaling_reference_cond-n32a0.05uniformb3c16h0.25earlyall_c48_h0.03125_t2.json) · [64-site population reference](results/scaling_reference_cond-n64a0.05uniformb2c12h0.25_c48_h0.0625_t8.json) · [Signed scores and convergence comparisons](results/scaling_signed_summary.csv)

At N32, asymmetric buffers that work well on compact rings do not uniformly lower the accumulated error. These matched comparisons all use α = .05, the uniform odd preparation, the streamed update, seam work factor two, maximum step .25, and the cap-96 independent reference. Increasing the cap at (7,3) from 24 to 32 gave .01417. The direction and the regular cap both interact with truncation along the trajectory.

| Total buffer sites | Regular cap | Balanced left/right | Peak signed error | Left-biased left/right | Peak signed error |
|---:|---:|---|---:|---|---:|
| 8 | 16 | (4,4) | .03015 | (6,2) | .03357 |
| 10 | 24 | (5,5) | .01337 | (7,3) | .01330 |
| 10 | 32 | (5,5) | .01288 | (7,3) | .01417 |

The two bond-24 errors differ by less than their sampling scatter. A larger 8/3 fit at bond 24 reached .01315. The Frobenius-norm estimates come from full configurations and include canonical-gauge drift. [Balanced bond-24 score](results/scaling_score_cond-n32a0.05uniformb5c24h0.25streamwork2_cond-p32a0.05uniformc96h0.03125.json) · [Directional bond-24 score](results/scaling_score_cond-n32a0.05uniformb7x3c24h0.25streamwork2_cond-p32a0.05uniformc96h0.03125.json) · [8/3 score](results/scaling_score_cond-n32a0.05uniformb8x3c24h0.25streamwork2_cond-p32a0.05uniformc96h0.03125.json)

### A two-stage 1% trajectory through time 8

At 32 sites and rate .05 the streamed lift uses (7,3) buffers and regular bond 32 up to time 2, then (8,4) buffers and bond 48 with the contracted rotation. Both stages use maximum step .25 and double the regular cap for cut relocation. Fixed (8,3) buffers at bond 40 and the same step still give .01386 on the fine reference. The staged trajectory uses 2,176 local gates and 61,225 adjacent swaps. It took **623.3 evolution CPU seconds, 650.2 evolution wall seconds and 127.5 MiB peak process RSS**. Bond-32 S-II-P reached time 8 in 665.4 CPU seconds and 168.9 MiB. Its signed error was .04286 and the independent continuous-time count lower bound was .01378. A time-8 speed ratio at matched accuracy remains unresolved. [Staged evolution](results/asymmetric_scaling_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25.json) · [Bond-32 S-II-P signed score](results/scaling_score_conditional-ring-siip32-a005-c32_cond-p32a0.05uniformc96h0.03125.json)

We checked time zero and all 34 accepted steps. At physical reference cap 72, step .015625, the peak was **.009581** at time 8, with sampling interval .009362–.009795. A fresh holdout with 131,072 samples from each law gave .009612 (.009529–.009694). Against cap 96, step .03125 at time 8, 131,072 samples per law gave .009639 (.009549–.009728). Sampled prefixes needed no material positivity repairs. An independent sign check found zero negative amplitudes in 1,048,576 Born samples at time 8, giving a one-sided 95% upper limit .00169 on the norm of the negative amplitudes. This is an empirical pass conditional on the physical references. The statistical intervals omit physical-reference truncation and integration errors. [All endpoints](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc72h0.015625all.json) · [Terminal holdout](results/staged_terminal_holdout.json) · [Cap-96 terminal score](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc96h0.03125_t8.json) · [Sign check](results/scaling_sign_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_t8.json)

The highest-resolution time-8 check combined cap 96 and step .015625 with 131,072 samples per law. Its estimate was **.009684** (.009594–.009773), with zero clipped conditionals or empty sampled prefixes. At this step the cap-72 and cap-96 reference roots themselves differed by .000439 (.000313–.000536). This is comparable to the .000316 margin below the target, and measures finite-reference sensitivity. [High-statistics cap-96 result](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc96h0.015625all_t8.json) · [Cap refinement at fixed fine step](results/scaling_score_cond-p32a0.05uniformc72h0.015625all_cond-p32a0.05uniformc96h0.015625all_t8.json)

The same root continued to time 12 with unchanged late settings. A high-count holdout (262,144 samples per law at each clock) gives **.009895** at time 8.25 (.009834–.009955) and **.010131** at 8.50 (.010066–.010195). At time 12 the error is .013302 (.012923–.013671) against cap 72, step .015625 and .013253 (.012879–.013617) against cap 96, step .03125. Every .25 endpoint was checked on the fine reference. The additional evolution took 397.2 CPU seconds and 136.0 MiB peak RSS. Restarting each independent physical reference and replaying one previously saved interval reproduced its normalized population TT to $5.6\times10^{-14}$ or better. [Crossing holdout](results/staged_transition_holdout.json) · [Fine-reference continuation](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25-t12_cond-p32a0.05uniformc72h0.015625-t12.json) · [Second continuation reference](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25-t12_cond-p32a0.05uniformc96h0.03125-t12.json)

At 64 and 128 sites the radius-three/bond-16 moving-cut lift at rate .05 gives early peaks of .00563 and .00747 through time 1. At 256 sites it misses by the final endpoint (.01027), but radius four, stored bond 20, and maximum step .125 reduce the peak to .00456 (sampling interval .00450–.00463) in 84.1 CPU seconds and 95.1 MiB. These changing large-ring controls have independent timestep/bond refinements and every accepted endpoint was scored. [Early size controls and reference sensitivities](results/early_signed.csv)

Two further absorbing controls at 32 sites used (7,3) buffers, regular cap 16, step .25, the contracted update and relocation work factor two. Time zero and all 34 accepted steps were compared to one independent population cap-48, step-.03125 reference per rate; both peaked at time 8. At α = .15 the signed estimate was **.02111** (empirical two-standard-error interval .02023–.02195, 58.6 CPU s, 94.6 MiB); at α = .30 it was **.03092** (.02948–.03229, 59.2 CPU s, 94.3 MiB). The cost figures have the ordinary scored-run scope. No material positivity repairs occurred along the sampled reference paths. [Absorbing .15](results/scaling_reference_cond-n32a0.15uniformb7x3c16h0.25contractedwork2all_c48_h0.03125_t8.json) · [Absorbing .30](results/scaling_reference_cond-n32a0.3uniformb7x3c16h0.25contractedwork2all_c48_h0.03125_t8.json)

At the shared **1% target through time 1** the changing 32-site absorbing state admits a matched fresh-process timing. Both trajectories were scored at every accepted endpoint against population cap 48, step .03125. Measurements below are medians of three independent observer-free replays. Each replay reproduces the scored gate or projected action count. The lift’s regular cap was 16 and S-II-P’s was 24 (160-vector MINRES budget).

| Time-1 model, uniform odd at α = .05 | Peak signed error | CPU seconds | Peak RSS, MiB | Work |
|---|---:|---:|---:|---:|
| Radius-three lift | .004233 | 4.88 | 53.8 | 384 local gates |
| Optimized S-II-P | .001521 | 29.51 | 107.9 | 1,854 projected actions |

The measured transient advantage was **6.05× in CPU and approximately half the RSS**. The complete time-8 comparison must be evaluated separately. [Fresh-process timing and individual measurements](results/scaling_early_cost_timing.csv) · [Matching numerical profiles](results/scaling_early_cost_profiles.json)

At 64 sites through time .5 the radius-three lift and cap-24 S-II-P both met 1%. Three-run medians gave 4.69 CPU seconds / 53.5 MiB for the lift and 40.49 seconds / 184.3 MiB for S-II-P. At 128 sites through .125, both met .001, with 4.12 seconds / 51.4 MiB for the lift and 18.72 seconds / 342.4 MiB for S-II-P. All timing replays exclude scoring and verify the measured number of actions. [Matched larger-ring prefix timings](results/scaling_prefix_cost_timing.csv) · [Scored profiles](results/scaling_prefix_cost_profiles.json)

The tighter early test uses radius four, cap 24, maximum step .0625, streaming block updates and a work cap of 48 during cut relocation. Against population cap 48 and reference step .03125 the 34-endpoint peak through time 2 is **.000817**. Against cap 72 and reference step .015625 it is **.000838**, with empirical upper two-standard-error value .000858. The evolution took 82.45 CPU seconds in the scored run. For the weaker radius-three, cap-16 lift at the same physical rate, running through time 32 gives a peak lower bound of .0687. At active rate .80 and the same settings the corresponding lower bound through time 16 is .0395. [Strict early score](results/scaling_reference_cond-n32a0.05uniformb4c24h0.0625strict_c72_h0.015625_t2.json) · [Longer absorbing run](results/scaling_n32_a0.05_uniform_b3_c16_h0.25_t32_moving.json) · [Longer active run](results/scaling_n32_a0.8_uniform_b3_c16_h0.25_t16_moving.json)

For the N32 absorbing reference at time 8, simultaneous increases in population cap (24 to 32) and time resolution (.0625 to .03125) changed the global physical square root by an estimated .02082. At fixed .03125 step this difference fell to .00171 from cap 48 to cap 72, and .000493 from cap 72 to cap 96. Halving the time step once more at cap 48 changed the root by at most .000124, including .000085 at time 8. The first fine-step run encountered SVD nonconvergence before time 4. The finite-matrix QR-based driver retry reached time 8. These reference differences were measured with the same two-law estimator, assigning positive square roots to both population TTs. [Fine-step comparison](results/scaling_score_cond-p32a0.05uniformc48h0.03125_cond-p32a0.05uniformc48h0.015625.json) · [Retained failure and recovery](results/scaling_failure_population_c48_dt0.015625.json) [Cap 24/32](results/scaling_score_cond-p32a0.05uniformc24h0.0625_cond-p32a0.05uniformc32h0.03125.json) · [Cap 48/72](results/scaling_score_cond-p32a0.05uniformc48h0.03125_cond-p32a0.05uniformc72h0.03125.json) · [Cap 72/96](results/scaling_score_cond-p32a0.05uniformc72h0.03125_cond-p32a0.05uniformc96h0.03125.json)

Applying the complete 32-site staged schedule unchanged on 64 sites gave .00964 at time 5.25 and .01036 at time 5.75. The measurement at 5.50, .00998, straddled the 1% threshold. At time 8 a bond-96 population reference and 262,144 total samples gave .01385 (.01376–.01394). The 64-site lift took 1,046.7 CPU seconds and 134.5 MiB. [Signed transfer holdouts](results/scaling_score_cond-n64a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p64a0.05uniformc96h0.03125all_t5.25-5.5-5.75-8.json) · [Evolution costs and cut losses](results/asymmetric_scaling_cond-n64a0.05uniformstaged7-3c32-8-4c48h0.25.json)

## Replay

Use one BLAS thread per process. The C99 sampler needs a C compiler. The observer builds its native library in the temporary directory. The replay module builds the dependency-ordered commands directly from the archived receipts. It checks that each saved root and population has a producer. Its commands cover histogram generation, every recorded lift, the large S-II-P controls, all reference refinements including physical-vs-physical comparisons, full signed scores with their sample counts, sign checks and block parity checks. The scratch directory holds regenerated tensors. Run them from the repository root. Smaller reference/trajectory runs and every difficult configuration retain their reached times.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
p=transition_tdvp.swssb_conditional
python3 -m "$p.scaling_replay" --work /tmp/swssb-large-snapshots > /tmp/swssb-large-runs.sh
sh /tmp/swssb-large-runs.sh
python3 -m pytest -q transition_tdvp/swssb_conditional/scaling_test.py
```

For asymmetric buffers the positional width accepts a pair such as `6,2`, in left, right order. A representative independent signed comparison can be run without storing large tensors in Git. The second command computes the physical reference and scores its common clocks against the first command’s snapshots; the final command measures negative Born weight.

```sh
root=/tmp/cond-n32a0.05uniformb3c16h0.25
physical=/tmp/cond-p32a0.05uniformc48h0.03125
python3 -m "$p.scaling" 32 .05 uniform 3 16 .25 --time 8 --layout moving --stop --snapshots "$root"
python3 -m "$p.scaling_reference" 32 .05 uniform 48 .03125 8 "$root" --save-populations "$physical"
python3 -m "$p.scaling_sign" "$root"
```
