# Physical S120 trajectories with independent onsite dephasing

The dephased S120 model reaches time 8 at **16 sites with peak signed-root error bounded by 0.0098431**. The evolution uses stored root bond 6 and force work bond 12 throughout. Smaller time-4 runs at sizes 6, 8, 10 and 12 use the same storage and work caps. The target is a signed Frobenius root error of 0.01 at every accepted endpoint. The positive finite-channel opening starts from the polarized vacuum and ends at time 0.01. For sizes 6 through 12 the maximum error occurs at that opening. The largest 16-site upper bound occurs at time 0.033833. The time integrator evolves the physical root over the rest of the trajectory.

| Sites | Peak signed error | Terminal signed error | Fresh forces | Projected actions | Evolution / scoring seconds |
|---:|---:|---:|---:|---:|---:|
| 6 | 0.001602 | 0.000189 | 82 | 703 | 3.74 / 0.06 |
| 8 | 0.002503 | 0.000133 | 61 | 669 | 8.82 / 2.50 |
| 10 | 0.003424 | 0.000121 | 70 | 749 | 20.07 / 3.03 |
| 12 | 0.004246 | 0.000120 | 64 | 922 | 35.55 / 114.53 |

All four use onsite rate 1, BS3(2) with endpoint force reuse and Lawson propagation, a local time tolerance of 0.001 and at most 40 unpreconditioned MINRES directions per force. The direct source contraction uses the current root twice in the Liouvillian. A real Hermitian tangent frame supplies the projected anticommutator. Each solve reports the true residual before radial removal and force compression. The Lawson split applies the commuting physical channel to the root and increments within a step. The opening and independent observer are the two stages where this example uses its known polarized preparation.

Some early solves hit the iteration cap in the table above. Raising that cap at sizes 8, 10 and 12 produces complete paths on which **every fresh solve meets relative residual 1e-5**. The maxima stay at 0.002503, 0.003424 and 0.004246. At size 12 the 61 solves take 745 projected actions and 42.12 seconds. Independent scoring takes another 130.60 seconds. At onsite rate 2, a held-out eight-site run with the same local controls as the resolved eight-site rate-1 run gives peak error 0.001192 and terminal error 0.000064. All 55 force solves converge. Timings use one BLAS thread per process on a shared host.

For sizes up to eight, a finite Kraus-factor SVD gives the reference root. Sizes 10 and 12 use two dense complement-symmetry eigensolves of the exact finite-channel density evaluated at the physical observation time. This independent observer has exponential cost in site count. Its point estimates are binary64 distances. Numerical evolution never reads the reference. The benchmark records all accepted and rejected trials and retains the root at the largest recorded upper error. [Trajectory journals and worst roots](results/spin/)

## Matched time 8 with every force solve resolved

New vacuum runs at sizes 8, 10 and 12 use identical bond and integration controls to their fully resolved time-4 runs. The force iteration caps are 160, 220 and 240 respectively. Every fresh solve meets the common relative residual tolerance of 1e-5, with zero rejected steps. The maximum errors still occur at the opening.

| Sites | Peak signed error through time 8 | Terminal signed error | Fresh forces | Projected actions | Evolution / scoring seconds |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.002503 | 0.0001453 | 103 | 839 | 59.17 / 11.74 |
| 10 | 0.003424 | 0.0001320 | 97 | 854 | 100.39 / 12.57 |
| 12 | 0.004246 | 0.0001385 | 91 | 865 | 99.82 / 319.36 |

The 8-, 10- and 12-site runs reproduce the accepted clocks and signed errors of their time-4 prefixes. Timings vary with host load. The dominant additional measurement cost at 12 sites is the independent dense eigensolve at each accepted endpoint. [Prefix check](results/spin/long_prefix.json) · [Journal and worst-root audit](results/spin/verification.json)

## Numerical components

At size 8 the earlier identity-metric GMRES implementation with the same opening, bond and time controls takes 15.10 seconds and 711 projected actions. The general implementation takes 8.82 seconds and 669 actions. The maximum errors agree at the common opening. This comparison includes the effect of the real Pauli kernels and the change in Krylov method. At the 1% threshold and time 8, the earlier model-specific counter-metric route reached 0.000562 in 640 projected actions and 11.85 seconds on its original benchmark. The corresponding unpreconditioned eight-site run takes 839 actions and 59.17 seconds on the currently shared host. [Earlier fixed-target comparisons](../unified_siip/results/accuracy_targets.csv) Omitting the Lawson split still meets the target, with peak 0.002666, but costs 535 fresh solves, 2,882 projected actions and 66 rejections. The simpler step algebra costs less per stage and the measured wall times are close.

At the worst time for size 10 and onsite rate 1, a bond-6 spatial TT-SVD of the independent reference has error 0.000133. The stored opening has error 0.003424. At size 12 the corresponding cut floor is 0.0000520 and a TT-SVD at the same bond attains 0.0001515, against an evolved opening error of 0.004246. [Size-12 representation diagnostic](results/spin/representation_n12.json) Changing the opening duration to 0.001, using window 4 and tightening the force budget yields a complete size-10 trajectory with peak 0.0006254. Changing just the opening duration while keeping the original window and solver gives a budget-limited run with peak 0.281. The spectra near the vacuum are poorly conditioned even at positive onsite rate. The smaller opening alone gives no reliable improvement.

The optional marginal initialization uses the same local-Sylvester construction as the pump. It contracts one- and two-site marginals of the current squared root and generator action and passes that estimate to the full projected solve. With the 40-direction cap at size 10, it changes 749 actions to 507 and makes all 70 solves converge. It gives the same 0.003424 maximum error and incurs additional contraction cost. The previous-force initialization remains available.

## Large-size measurement

The unseeded 16-site path with the 40-direction budget stops at time 0.2684 after 81.37 seconds. All 52 fresh projected solves exceed the requested 1e-5 relative tolerance. The independent sector and stationary-state intervals reach upper bound 2 earlier on the path. With the generic marginal seed, the 16-site evolution reaches time 4 in 22 accepted steps, zero rejections and 95.33 seconds. All 64 fresh solves converge and take 582 projected actions. The terminal signed upper bound is 0.000231. The original sector observer returns transient upper bounds as large as 2. The replay below resolves every one of these intervals.

An additional polynomial-cost observer bounds the error of a supplied Hermitian root at an individual time. In the excitation basis, group the rows of the residual $R=X^2-\rho(t)$ by their excitation count. Each group $h$ has at most $d_h=\binom{N}{h}$ rows and measured Frobenius norm $u_h$. Summing the rank/Frobenius bound over these groups gives $\|R\|_1\leq\sum_h\sqrt{d_h}u_h$. The tensor contraction computes the squared masses on all $N+1$ groups in polynomial time at fixed bond. A separately constructed positive finite-window Gram $G$ controls the negative part of $X$ through $\|X_-\|_F\leq\|X-G\|_F$. The Powers–Størmer inequality on $X^2$ and $\rho(t)$ then gives the signed upper bound

$$
  \|X-\sqrt{\rho(t)}\|_F
  \leq 2\|X-G\|_F+\sqrt{\sum_h\sqrt{d_h}u_h}.
$$

On the saved 16-site state at time 0.125, the bound is 0.07366. It improves the earlier upper bound 2 at this checkpoint but remains above 0.01. The calculation leaves the trajectory and its journal intact. Independent dense cases through size 12 show how conservative this bound is. [Checkpoint comparisons](results/spin/observer_comparison.json)

A second comparison uses independent positive Gram tensors constructed from exact finite-channel fourth roots on overlapping windows. At the saved 16-site state from the unseeded run at time 0.125, widths 7, 8 and 9 give estimated signed errors 0.0078042, 0.0078049 and 0.0078048 across the tested factor bonds. On the saved marginal-seeded state at time 0.080568, widths 8 and 9 at factor bonds 16 and 18 give 0.00150022 and 0.00150011. An exact dense ten-site calibration at the same clocks measures reference-construction errors around 2e-5 for width 8 and factor bond 16. Window convergence and the smaller-system calibration provide point estimates. [Finite-window comparisons](results/spin/window_reference.json)

A separate residual check bounds the signed error at each of these two saved times. Let $G$ denote the normalized positive window Gram, $Q$ its normalized Hermitian compression to work bond 16, and $u$ the excitation-row nuclear-norm bound on $Q^2-\rho$. Schatten Hölder gives $\|G^2-Q^2\|_1\leq 2\|G-Q\|_F$. Applying Powers–Størmer to $G^2$ and $\rho$ yields an upper error of $\|X-G\|_F+\sqrt{2\|G-Q\|_F+u}$. The width-9, factor-bond-18 calculation gives **0.008474 at the saved seeded state** and **0.01409 at the saved unseeded state**. These two measurements concern individual saved checkpoints. [Checkpoint residual bounds](results/spin/window_reference_refined.json)

## Refined global scoring at 16 sites

A fresh 16-site replay with the marginal initializer reproduces the 23 accepted clocks and original signed-score intervals through time 4. The independent comparator is evaluated only after acceptance. Fourteen endpoints have broad original intervals and receive the width-9 Gram bound above. Two of those endpoints, at 0.01 and 0.02, require a wider reference. At width 10 and factor bond 22 we retain a normalized work-bond-20 comparator $Q$ and account for its measured displacement from the positive Gram in the reference radius. The residual products use at most bond 400 before the linear density contribution is added. These observer bonds are independent of the state/force evolution bonds 6/12.

Every accepted interval then lies below **0.01**, with **peak upper bound 0.0098431 at time 0.0338331**. The peak lower bound is 0.0037243 and the terminal upper bound is 0.00023061. The replay uses 34.48 seconds of evolution and 136.10 seconds of independent scoring on the shared host. All 64 projected solves converge. The stored window-state cores, fine reference cores and per-endpoint intervals permit checks without evolving another trajectory. [Original replay with width-9 refinements](results/spin/full_path_window_score.json) · [Final per-endpoint bounds](results/spin/full_path_refined.json)

A fresh 16-site vacuum trajectory then reaches **time 8** with **peak upper bound 0.0098431** and terminal upper bound 0.00023061. All 94 fresh projected solves meet relative tolerance 1e-5 and take 679 operator applications. All 33 accepted endpoints are scored. At the fourteen broad early endpoints the replay computes the actual tensor Frobenius distance to the corresponding saved physical root and adds it to the earlier upper bound. The largest measured displacement is 2.43e-15. Other endpoints receive fresh independent scores. Evolution takes 39.97 seconds, and the observer takes 0.25 seconds in addition to the 136.10 seconds previously spent establishing the prefix bounds. The verification driver checks both complete journals, early fine-reference distances and the independently rescored terminal root. [Time-8 trajectory](results/spin/full_path_T8.json) · [Replay and extension audit](results/spin/verification_large.json)

## Reproduction

From the repository root, use a new tag for each run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.general_offcritical.spin_study replay12 \
  --sites 12 --horizon 8 --dense-limit 12 --iterations 240 --seconds 200
python3 -m transition_tdvp.general_offcritical.spin_study replay8_g2 \
  --sites 8 --gamma 2 --horizon 4 --iterations 160
python3 -m transition_tdvp.general_offcritical.spin_bound \
  transition_tdvp/general_offcritical/results/spin/general_n16_worst.npz
python3 -m transition_tdvp.general_offcritical.spin_window_score
python3 -m transition_tdvp.general_offcritical.spin_window_score --bounds
python3 -m transition_tdvp.general_offcritical.spin_replay
python3 -m transition_tdvp.general_offcritical.spin_replay --refine-early
python3 -m transition_tdvp.general_offcritical.spin_extend
python3 -m transition_tdvp.general_offcritical.spin_verify
python3 -m pytest -q transition_tdvp/general_offcritical/spin_test.py
```
