# Physical-site creation pump

The open chain has bond jumps $c_j^\dagger+c_{j+1}^\dagger$. Independent onsite creations at rate $\gamma=1$ remove the dark orbital. The original model has $\gamma=0$ and the staggered orbital remains empty. The physical MPO represents the signed root $X$ and has local dimension four. Each smooth stage computes the two-site Hermitian tangent solution of $B^*\{X,Bv\}=B^*\mathcal L(X^2)$ using the common MINRES solver. The stage removes the radial component and rounds the force. The time integrator uses embedded BS3(2) in $\sqrt t$ with endpoint force reuse.

## Signed trajectory accuracy

The signed upper error target is 0.01 over every accepted endpoint from the vacuum through $T=8$. Elapsed times exclude the independent scorer and include rejected proposals. Measured RSS includes scoring. The following rows use the same four-iteration MINRES cap. The last column counts fresh solves attaining the requested residual before force rounding.

| Model | $N$ | Opening | Root/force cap | Reached | Worst upper | Final upper | Evolution seconds | RSS MiB | Converged |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| onsite gain | 8 | positive product | 16/32 | 8 | 0.000843 | 0.000740 | 10.4 | 91.3 | 152/175 |
| onsite gain | 32 | positive product | 16/32 | 8 | 0.004037 | 0.002968 | 107.5 | 243.0 | 231/265 |
| onsite gain | 64 | positive product | 16/32 | 8 | 0.007814 | 0.005449 | 250.7 | 453.0 | 305/325 |
| dark mode | 8 | positive product | 24/48 | 8 | 0.001948 | 0.001320 | 233.1 | 118.5 | 160/163 |
| dark mode | 12 | positive product | 24/48 | 8 | 0.005314 | 0.005080 | 214.3 | 277.0 | 152/193 |
| dark mode | 16 | direct Schmidt | 28/56 | 8 | 0.008536 | 0.008219 | 1204.9 | 385.3 | 154/226 |

The off-critical $N=8,32,64$ rows all use the same width-six fit, rank tolerance $10^{-5}$, embedded tolerance $4\times10^{-4}$, and root/force caps 16/32. At $N=64$ the upper errors were 0.000219 after opening, 0.000740 at 0.01, 0.003589 at 0.125, 0.005535 at 0.5, and 0.005834 at 4. The largest upper error occurred at $t=1.8205$. All 109 accepted advances contribute to the accuracy score. The 1,287 projected matvecs used 92.7 solver seconds, while tangent/source setup, fitting the seed, and rounding the force used 56.2, 21.6, and 28.6 seconds. The independent scorer took 54.7 additional seconds. At the worst endpoint a cap-16 construction reaches 0.0001662, against the evolved interval [0.007482, 0.007814]. The evolved lower endpoint is 45 times this constructive upper bound.

The off-critical $N=32$ upper errors were 0.000153 after its opening, 0.000411 at 0.01, 0.002763 at 0.5 and 0.003140 at 4. The path peaked at $t=1.7323$. At that endpoint the same-bond constructive upper error was 0.0001192 and the evolved interval was [0.003799, 0.004037]. The lower endpoint already exceeds the constructive bound by a factor of 31.8. At critical $N=16$, the corresponding constructive upper bound was 0.003907 at $t=6$, compared to the evolved interval [0.008202, 0.008536]. That path used its known analytic branch followed by signed-root Schmidt truncation at the opening.

The critical $N=16$ model kept actual ranks 13, 14, 27 and 28 at $t=10^{-4}$, 0.001, 0.01 and 0.125 when a state rounding tolerance of $1.5\times 10^{-5}$ was used, with cap 28 and embedded tolerance $4.5\times10^{-4}$. Early rank-saturated cap-32 runs exhausted their budgets at $t=0.279$ and $t=0.252$. Since local time tolerance and cap also differed, these runs do not isolate a rank-only speedup. The off-critical $N=32$ positive path used 1,063 matvecs and 13.5 independent scoring seconds. Its nonconverged solves are retained in the error and timing results. [All trajectory measurements](results/pump_trajectories.csv)

The public critical profile uses a common time tolerance of 0.0004 and state tolerance of 0.000015. With the fit covering all sites through size twelve, its eight-site and twelve-site peaks were 0.001933 and 0.005314. The tighter eight-site row in the table is the matched baseline for the force and opening ablations. [Eight-site common controls](results/pump_g0_n8_common.json.gz)

## Reducing the 64-site working bond

The fixed-size sweep above uses regular cap 16. A second 64-site trajectory meets the same global target at **regular cap 12 and force cap 24**. Its single positive opening borrows the force budget and stores a bond-16 Gram. All smooth accepted states fit bond twelve. The fit radius is eight, the relative state tolerance is 0.00006, the embedded tolerance is 0.0005, and each MINRES solve uses at most four directions. The difference between the first two rows is only the force tolerance.

| Regular / force cap | Stored opening bond | MINRES relative tolerance | Worst signed interval | Terminal upper | Projected actions |
|---|---:|---:|---:|---:|---:|
| 12 / 24 | 16 | 0.0015 | [0.01033, 0.01067] | 0.007951 | 949 |
| 12 / 24 | 16 | 0.0005 | [0.008834, 0.009171] | 0.005836 | 1,213 |
| 14 / 28 | 25 | 0.0015 | [0.01057, 0.01091] | 0.008419 | 1,004 |

At regular cap twelve, tightening the force tolerance brought the peak below 1% by adding 264 projected actions. Increasing the regular and corresponding work caps at the relaxed tolerance left the peak above 1%. The two cap-twelve runs both took 98 accepted advances, and all three peaks occurred around time 1.8. The direct bond-twelve construction at the tighter run’s worst clock attains 0.0005214. These comparisons locate a force-accuracy limit even after the storage cap is reduced. [Relaxed cap twelve](results/pump_efficient64.json.gz) · [Tighter cap twelve](results/pump_cap12_tighter64.json.gz) · [Relaxed cap fourteen](results/pump_cap14_wide64.json.gz) · [Same-bond controls](results/pump_capacity.csv)

Sequential reference-free runs in separate processes measured 232.4 s elapsed, 232.0 s CPU and 513.3 MiB peak RSS for the 16/32 configuration, versus 105.8 s elapsed, 105.7 s CPU and 325.1 MiB peak RSS for 12/24. The lower-cost configuration runs 2.20 times faster and uses 37% less peak RSS at the shared 1% accuracy target. The measurement includes interpreter startup and all force, retraction and integration work. The positive rank-opening interval and any rejected steps are included. [Reference-free process measurements](results/pump_cost.csv)

A fully observed replay of the final 16/32 implementation reproduced the reference-free run’s 109 steps, 325 fresh solves and 1,287 projected actions. The earlier positive trajectory used 1,286 actions. Near time 3.495 a residual in the earlier implementation lay just under the 0.0005 cutoff. The updated implementation took one more action there. The accepted meshes differed by at most 0.00188 in physical time and the peak upper error moved from 0.007816 to 0.007814. The 12/24 replay matched all 98 steps, 292 forces and 1,213 actions. [Current 64-site journal](results/pump_g1_n64_replay.json.gz) · [Earlier journal](results/pump_g1_n64_positive.json.gz) · [Cost reconciliation](results/pump_cost.csv)

## Finite rank opening

The numerical input is the vacuum at time zero. During the single opening interval $h=10^{-4}$, diagonalize the *physical jump Gram*. In the open chain's fixed staggered cosine basis its rates are $\lambda_k=\sum_j|u_{jk}+u_{j+1,k}|^2+\gamma$. The two nonnegative canonical amplitudes in each mode become $e^{-h\lambda_k/2}$ and $\sqrt{-\operatorname{expm1}(-h\lambda_k)}$. All later stages read just the spatial root and the generator.

The positive-semidefinite bridge Schmidt-truncates the **fourth** root at factor bond $\lfloor\sqrt\chi\rfloor$, then stores the normalized product $HH^\dagger$ at its full product bond. No lossy operation follows the product before the first smooth stage. Its conservative local error bound combines the factor's truncation with the explicit Frobenius normalization. The direct signed-root Schmidt bridge is a useful accuracy control. Its ideal input is positive, while the spatial truncation permits small negative eigenvalues. The Givens control builds the channel by a sequence of physical rotations.

At $N=64$, $\chi=16$, $\gamma=1$, the three opening-only signed upper errors were $0.0002192$ for the positive product, $1.76\times10^{-7}$ for direct Schmidt, and $1.33\times10^{-6}$ for Givens. Their elapsed times were 2.25, 3.96, and 20.16 seconds on a shared host. With $\gamma=0$ the positive product reached $0.00536$ at the same cap. Small-chain tests compare to the dense channel and check the stored spectrum. The analytic scorer and the direct opening share the Schmidt construction at the opening endpoint. The Givens and dense checks exercise independent implementations.

## Force cost

The physical generator MPO and each of the two copies of $X$ enter the source contraction separately. The code contracts one copy with the cut environment, then the second copy, then the small generator core. This removes a dense operator on the combined generator and root bonds. No $X^2$ state is materialized or propagated. The same factorized source accepts any compatible qubit Liouvillian MPO.

For each gain jump $L$, the seed fits $LX$ by $X\sum_i z_i c_i^\dagger$ inside a radius-$R$ interval, minimizing the Hilbert–Schmidt distance on the current state. The local Gram and cross terms enter a small least-squares solve. The pump's real symmetric fitted coefficients define the paired raising/lowering rotation. A batched sweep carries just the pending Jordan–Wigner endpoints. It stores $O(NR)$ scalar entries and $O(R\chi^2)$ open-end transfer workspace in addition to the suffix environments. At $\gamma>0$ the fitted rotation is exactly represented by fixed-width physical MPO rails of width at most $2+4(R+1)$. Only the seed uses the fit. MINRES always measures the full projected equation. At $\gamma=0$ the signed generator is projected off the known staggered dark vector before the seed is encoded. This changes the seed only; the physical state receives no dark-orbital projection. Critical tests that fit all sites incur additional size-dependent costs.

The separate-root source and bounded seed give the same projected vectors as the previous implementations to $1.2\times10^{-14}$ relative or better. At fixed cap 16 the measured source times fell from 2.43 to 0.994 seconds at $N=32$ and from 5.17 to 2.02 seconds at $N=64$. The seed fell from 0.561 to 0.349 seconds and from 1.56 to 0.725 seconds respectively. At $N=16$ the former seed was faster. Each comparison uses the median of three interleaved measurements after warm-up, with one BLAS thread per process on a shared host. Those numbers measure source or seed contraction, independently of step selection. See [components](results/pump_components.csv) and [openings](results/pump_openings.csv).

Warm CPU and allocation measurements separate the kernel changes from host load. At $N=64$, $\chi=16$, the projected source used 0.774 CPU seconds and 119.74 MiB of traced peak allocation, versus 1.800 seconds and 306.43 MiB in the fused implementation. The banded force seed used 0.235 CPU seconds and 46.19 MiB, versus 0.450 seconds and 44.36 MiB for compiled words. The seed's shorter run time and fixed-width representation coexist with a slightly higher measured peak for this size. The allocation test starts after both the physical state and tangent frame have been built. [Allocation measurements](results/pump_allocations.csv)

## Observers and ablations

A separate positive analytic root gives an interval for the signed Frobenius error of every accepted endpoint. The scorer refines its reference bond if the truncation radius exceeds one tenth of the target. Global passes require reaching $T=8$ and every measured upper error at most 0.01. These checks cover the accepted mesh; no interval between endpoints is certified. A budget stop is reported with the actual reached time. Time includes rejected trials and excludes scoring. Process maximum RSS includes the scorer and the Python runtime. Per-stage convergence counts refer to the full pre-round MINRES equation.

The journals contain step sizes, actual ranks, individual residuals, force truncation, conditional positivity checks, independent scored intervals and stage timings. The capacity comparison at the worst-scored endpoint gives a necessary cut-tail lower bound and a constructive same-bond upper bound for representing the exact root. Their distance from the evolved error locates avoidable numerical overhead.

On the common time grid $0.125,0.5,1,2,4,8$, the largest necessary single-cut bond for 1% was 4 for every $\gamma=1$ chain at $N=8,16,32,64$. The analogous critical floors were 13, 17, 18 and 19. In particular the critical bond-16 lower bound exceeded 1% from $N=16$ on this grid. A cut floor applies to every MPO at that bond and gives a necessary condition. The normalized Schmidt construction in the capacity table gives a sufficient approximation at an observed time and bond. [Rank floors](results/pump_rank_floor.csv) and [same-bond capacities](results/pump_capacity.csv)

The $N=8$, $\gamma=0$ direct-Schmidt and Givens controls both reached $T=8$ at peak 0.001995. Removing only the dark-mode correction from the direct-Schmidt seed also passed the 0.01 target, at 0.002164, while the fraction of converged solves fell from 178/178 to 143/217 and the matvec count rose from 554 to 997. None of these paths uses a dark-sector projection of the stored root. The empty-dark-mode weight is at most the squared signed-root upper distance, since the analytic root has no support on the occupied dark sector.

The rank-saturated and adaptive-rank $N=64$ signed-Schmidt controls stopped at $t=0.649$ and $t=0.733$ under their wall budgets. Both maintained a sampled upper error below 0.006 before stopping. The previous physical-site implementation reached $T=8$ at $N=32,64$ with peak errors 0.002551 and 0.005785. Its host load, opening, accepted time mesh and rank controls differed. Interleaved CPU microbenchmarks above isolate the source and seed speedups. [Earlier pump study](../general_offcritical/pump.md)

## Reproduction

Run a positive-opening off-critical trajectory with the same signed target, root tolerance and local time-step control using

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -m transition_tdvp.compact_siip.pump_study repeat_offcritical \
  --gamma 1 --n 32 --cap 16 --radius 6 --state_tol .00001 --atol .0004 \
  --bridge factor --T 8 --target .01 --seconds 1500
```

The critical $N=8$ settings use `--gamma 0 --n 8 --cap 24 --radius 8 --state_tol .000004 --atol .0002`. The benchmark's `--bridge schmidt`, `--bridge givens`, `--source fused`, and `--seed no-dark` controls are independent of the production adapter.
