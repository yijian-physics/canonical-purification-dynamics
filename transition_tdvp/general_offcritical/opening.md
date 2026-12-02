# Force initialization after physical rank opening

A positive finite-channel opening supplies a branch at physical time `h`. Two evaluations of the opening map, at `s₀=√(0.9h)` and `s₁=√h`, give an initial physical force `(X(s₁²)−X(s₀²))/(2s₁(s₁−s₀))`. This one-sided finite difference accounts for the square-root behavior at the vacuum. The first smooth step encodes this guess in the current Hermitian tangent frame and solves the complete projected equation with MINRES. Each subsequent stage computes `P L(X²)` from the physical root being evolved. No Gaussian force or covariance propagation enters the smooth trajectory.

This initialization requires a physical rank-opening routine that can return the positive finite-channel root from the supplied initial state at two elapsed times. For this pump, the existing vacuum preparation uses the one-particle jump singular values and a spatial circuit. This model-specific opening is applied only on `[0,h]`. The smooth TDVP interval is `(h,T]`. The study scores intermediate states on the physical opening at `0.0001,0.001,0.01` and at each additional sampled opening time before h. Each such root comes from evaluating the same finite channel on the incoming vacuum. Each accepted smooth endpoint is then scored independently in global signed-root distance. The observer uses a separate Gaussian Schmidt export. The journals record every opening construction, including the extra evaluation used by the secant seed, and keep the scoring time separate.

At 12 sites with onsite gain γ=1, storage/work caps 16/32 and local tolerance `2e-4`, MINRES uses up to 96 iterations at a relative residual goal of `1e-5`. With `h=0.02` the finite difference reduces the first initial relative residual from 1 to 0.02035 and the first Krylov iteration count from 48 to 18. At `t=0.125` the cold and seeded errors have respective upper bounds 0.00300 and 0.00330. Both runs exhaust 180 seconds before `t=0.2`. A cheaper first solve alone has little effect on the full path here.

At `h=0.05` the physical opening has error upper bound `4.4e-6` at its end. The finite-difference seed starts at relative residual 0.02112, and the first MINRES solve meets its tolerance in 20 iterations. The partial 180-second run reaches `t=0.9651` with peak upper bound 0.003887. The peak through `t=0.125` is 0.001032, while the error upper bound at that checkpoint is 0.000852. All clock values are in the original physical time units.

At `h=0.05`, both N12 trajectories reach `T=1` below 1%. The unseeded path has maximum upper bound **0.004212**, 104 fresh forces, 4374 matrix actions and 250.94 seconds of evolution. Of its fresh solves, 101 meet their stage tolerance. The seeded trajectory has maximum upper bound **0.004103** through the same time. The first Krylov solve uses 39 iterations without the secant, and 20 with it. The similar global errors provide no case for requiring an extra opening-map evaluation.

The seeded N12 run continued on its original mesh to `t=2`, with maximum signed upper **0.009228** and peak lower **0.009113**, then exceeded its 510-second smooth budget. This archive supports the 1% target through `t=2`. Its planned `T=4` horizon remains incomplete.

The unseeded N12 run resumes from its saved numerical `T=1` endpoint with a cold force history, retaining every prefix score and cumulative cost. It reaches **T=4** with peak signed interval bounded above by **0.005994** and terminal upper bound **0.005854**. The prefix maxima at `t=0.125,1,2` are `0.001139,0.004212,0.005140`. The total includes 13,744 Krylov actions in 213 fresh force evaluations. Of these, 143 meet the requested `1e-5` projected residual. Independent end-to-end scoring establishes the measured global accuracy of this run. Its cumulative evolution and observer costs are 347.11 and 4.56 seconds on a shared workstation. A cold restart from the stored root can change subsequent step sizes and directions resolved near a numerical null space. The unseeded and seeded paths therefore do not isolate the effect of a single first slope beyond `T=1`.

The same trajectory reaches **T=8** after a second cold restart at `t=4`, retaining its entire history. Its peak signed-root upper bound remains **0.005994** and its terminal upper bound falls to **0.001109**. Cumulative costs are 520.49 seconds for evolution and 5.60 seconds for independent scoring. The 75 smooth accepted steps require 22,367 matrix actions. Of 301 fresh force solves, 143 meet the `1e-5` residual goal. All 88 post-T4 solves use their full budget, and the largest original relative residual on the path is `2.16e-4`. This substantial numerical overhead remains present even on the successful trajectory. [Score and restart checks](results/opening_audit.json)

The optional force extrapolation uses the preceding two physical force samples at a stage. It linearly extrapolates `√t F(t)` in `√t` with extrapolation distance at most the previous sample separation. At a rejected trial the integrator retains the accepted endpoint and its own force history. The extrapolated value supplies a starting vector for the complete projected Sylvester equation. In the matched N12 40-iteration, `rtol=1e-4` trial with `h=0.05`, extrapolation changes the observed peak upper bound through `t=0.5` from 0.1754 to 0.05651. Both exceed the 1% target. The extrapolated trajectory exhausts its budget at `t=2.132` with peak upper `0.09810`.

Run from the repository root with a single BLAS thread, for example

```sh
python3 -m transition_tdvp.general_offcritical.opening_study replay --h .05 --T 4 --n 12 --cap 16 --iters 96 --rtol 1e-5 --atol .0002 --seconds 510
```

To reproduce the unseeded continuation and its restart clock:

```sh
python3 -m transition_tdvp.general_offcritical.opening_study replay_cold --h .05 --cold --T 1 --seconds 350
python3 -m transition_tdvp.general_offcritical.opening_study replay_cold4 --resume replay_cold --T 4 --seconds 390
python3 -m transition_tdvp.general_offcritical.opening_study replay_cold8 --resume replay_cold4 --T 8 --seconds 250
```

`--cold` omits the first finite-difference guess. `--extrapolate` uses the stage-force history. The benchmark checks the reference after producing each state. Wall-clock budgets apply to the smooth integrator, and reported total evolution time also includes preparation of the opening and initial guess.
