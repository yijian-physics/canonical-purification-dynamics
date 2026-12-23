# S-II-P across small and large losses of conditional mutual information

**One projected solver and step controller reached a peak signed-root error below 0.01 on all 27 comparison paths and seven runs to time 8.** In each model a local channel could erase information about a distant site, making even the best unitary confined to the fitted window miss the 1% target on that channel. S-II-P could still update the correlation cheaply in these examples. The distinction is between the **spatial support of a gate** and the **cost of representing and updating a global tangent**.

![Signed-root errors of the two algorithms in six matched tests](results/comparison.png)

[Algorithm and derivation](algorithm.md) · [SWSSB](ring.md) · [S120](spin.md) · [Spatial pump control](pump.md) · [Reproduction](README.md)

## Benchmark and accuracy

Use the [previous local-lift experiment](../cmi_loss_lift/REPORT.md) with its physical channel order, buffer, initial state and signed reference. On an exact physical prefix, the loss of a particular elementary channel is $L=I_{\rm in}(S:E\mid B)-I_{\rm out}(S:E\mid B)$ in nats, where $S$ is the channel support, $B$ the buffer and $E$ the entire exterior. An ideal local lift has error at most $\sqrt L$. Large $L$ alone gives no lower bound. We check separate one-gate obstructions below. S-II-P integrates the **unsplit generator** and receives neither the split trajectory nor the CMI.

We measure $\max_t\|X_{\rm num}(t)-\sqrt{\rho_{\rm exact}(t)}\|_F$ at the supplied input, opening if needed, and **every accepted endpoint**, including internal time subdivisions. There is no sign, phase or ancilla optimization. Lift peaks use the original physical sweep endpoints. The two methods share those checkpoints. These measurements do not bound the continuous-time maximum or certify positivity. A single wrong branch can matter even if the density appears accurate.

## 1. Small loss with persistent or slowly decaying CMI

The seeded SWSSB ring has incoming CMI near $\log 2$ throughout. The biased S120 dimer chain has CMI at least 0.130812 nats. The zero-onsite-gain pump has an algebraic CMI tail. The small quantity in the table is the maximum **per-channel loss** measured on the lift path. No SWSSB computation records or conditions on global parity.

| Input and interval | Width | Max L | Exact motion | Lift peak | S-II-P peak | Lift / S-II-P seconds |
|---|---:|---:|---:|---:|---:|---:|
| SWSSB, 16 sites, seeded, 0 to 1 | 9 | 4.69e-7 | 0.226 | 0.00150 | 0.00272 | 0.096 / 0.184 |
| S120, 10 sites, biased, 0 to 1 | 6 | 9.91e-6 | 0.278 | 0.00350 | 0.000372 | 2.50 / 0.680 |
| S120, 10 sites, polarized, 0.01 to 0.02 | 6 | 1.31e-4 | 0.179 | 0.00245 | 0.00341 | 0.335 / 1.30 |
| Pump, 64 sites, 1 to 1.5 | 24 | 2.48e-5 | 0.861 | 0.00772 | 0.0000269 | 0.535 / 0.026 |
| Pump, 64 sites, 4 to 4.5 | 24 | 2.13e-5 | 0.180 | 0.00414 | 0.000796 | 0.463 / 0.029 |

[Matched runs](results/extended.csv) · [Every endpoint](results/extended_endpoints.csv) · [Ring losses](../cmi_loss_lift/results/swssb.csv) · [88 dimer gates](results/dimer_gates.csv) · [Polarized gates](../cmi_loss_lift/results/opening_gates.csv) · [Pump gates](../cmi_loss_lift/results/gaussian_gates.csv)

**Timing scope.** Single runs on arm64 with one BLAS thread. S-II-P wall times exclude preparation and observation, which have their own columns. The tables use the dense ring polar control for 16 sites, process CPU time for spin lifts and wall time for Gaussian fits. The Gaussian control includes cache construction and its existing auxiliary rotation calculation. Positive-time continuations supply the root to each method. Converting the polarized input to a finite train costs another 0.21 s and its error is counted. The settings were chosen for reliability across models. Individual faster options exist. At ten biased spins, width four takes 0.179 s with 0.00950 error. The original [Lawson S-II-P control](results/spin_baseline.csv) takes 5.18 s with 0.00223 error on this input. These are accuracy and work comparisons, with no universal speed ranking.

## 2. Large loss with a compact remote correlation

Keep every generator unchanged and alter the input. In the ring and S120 a fair bit has a distant copy flipped with probability 0.1. The ring partner lies opposite site zero. S120 couples the two ends in the computational basis. The pump starts with half-filled orbitals and coherence 0.45 between the normalized first bond mode and the last site. The first physical event acts at the near end. The table reports its exact loss at the original exposure, even when the numerical integrator subdivides time.

| Input | First exposure | First L | Any first gate missing the partner, error at least | Fitted lift peak | S-II-P peak | S-II-P steps / seconds |
|---|---:|---:|---:|---:|---:|---:|
| SWSSB, 16 sites | 0.125 | 0.08028 | 0.06183 | 0.45480 | 0.003669 | 11 / 0.561 |
| S120, 10 sites | 0.125 | 0.15893 | 0.12725 | 0.45938 | 0.000147 | 14 / 0.252 |
| Pump, 64 sites | 0.0625 | 0.13634 | 0.04474 | 0.42420 | 0.0000361 | 16 / 0.049 |

The respective horizons are 1, 1 and 0.5. Exact motions are 0.499, 0.459 and 1.404. The one-clock bounds apply to an exact incoming root. Later gates can compensate individual errors. The observed lift peaks describe the tested fits. The [ring Schmidt argument](../swssb_unconditioned/bounds.md) and [spin optimum](results/spin_pair.csv) give the first two numbers. For the [pump](results/gaussian_lifts.csv), write $P=FF^T$ for the doubled Slater projector. If $p,h$ denote the distant particle and reference-hole modes, the exterior observable $p^\dagger h+h^\dagger p$ has norm one and expectation $2P_{p,h}$. An active unitary leaves it unchanged. The difference of two expectations is at most twice their vector distance, hence $|\Delta P_{p,h}|=0.04474$ is a lower bound. The distant modes are outside even the largest fitting cache on the 64-site chain.

**What fixed the coarse failures.** With one Ralston RK3 step per lift output interval, the three peaks were 0.917, 0.0660 and 0.0166. Switching only to RK4 gave 1.185, 0.00464 and 0.00577. Halving that grid passed all three with 0.00611, 0.000740 and 0.000685. The common controller bounds predicted motion and compares both RK4 midpoint forces before committing. It spends additional solves on the rapid initial change. Fixed half steps can cost less when a good grid is known. [Fixed and adaptive controls](results/comparison.csv) · [Their endpoints](results/endpoints.csv)

**Size checks.** At 32 and 64 sites the seeded ring peaks are approximately 0.00258 and 0.00264. For the pair they are 0.00404 and 0.00408. At 64 sites S-II-P took 2.67 and 3.21 CPU seconds including input setup, compared with 5.41 and 5.75 for the capped MPS lift. The larger ring errors use independent population MPS sampling. The largest two-standard-error upper diagnostic is 0.00422, and the largest reference refinement shift is 0.000245 rounded upwards. Neither includes a rigorous bound on systematic error. The [costs](results/ring_extended.csv), [probes](results/ring_extended_samples.csv) and [lift timings](results/ring_timing.csv) include a 16-site cross-check. At 256 pump sites the remote-pair error reached 0.000260 in 0.865 s versus 0.4242 in 2.35 s for the lift.

## 3. Longer trajectories and the limits of the optimization

The initial controller passed the short comparisons. It failed on two extended tests. On the seeded ring an eight-dimensional bond lost important directions. On dephased S120 a warm start could propagate poorly constrained force components. The final [shared configuration](study.py) starts each MINRES solve at zero, caps it at 48 iterations and retries a step with a larger storage ceiling when the normalized compression displacement exceeds 0.002. The ceiling may grow from 8 to 20. The same controller applies to every preparation and rate. No selection rule uses an error against an exact root.

Two [ablation tests](results/ablation.csv) change one setting at a time. Holding the ring cap at 8 raised the peak from 0.00670 to 0.05416 through time 8. Enabling warm starts raised the dephased spin peak from 0.00654 to 0.16153 by time 0.125. These comparisons include the resulting changes of step sequence and rank.

| Time 8 from preparation | Peak | Final | Evolution s | Missed residual tolerance / solves |
|---|---:|---:|---:|---:|
| SWSSB, 16 sites, seeded, α = 0.8 | 0.00670 | 0.00670 | 21.63 | 123 / 170 |
| S120, 10 sites, γ = 0 | 0.00742 | 0.00000042 | 8.75 | 44 / 314 |
| S120, 10 sites, γ = 1 | 0.00654 | 0.00000018 | 3.58 | 32 / 312 |
| Pump, 64 sites, γ = 0 | 0.00149 | 0.00113 | 0.56 | 0 / 408 |
| Pump, 256 sites, γ = 0 | 0.00974 | 0.00500 | 6.53 | 0 / 600 |
| Pump, 64 sites, γ = 1 | 0.000714 | 0.000099 | 0.47 | 0 / 444 |
| Pump, 256 sites, γ = 1 | 0.00318 | 0.000242 | 6.03 | 0 / 644 |

[Long runs](results/long.csv) · [All accepted times](results/long_endpoints.csv). The physical polarized and vacuum openings are included in peak errors. The 256-site original pump comes closest to the target at time 0.1952. The largest relative residual on the long ring run is 0.00694 against a request of $10^{-5}$. The iteration limit was active, so passing the trajectory test does not establish convergence of every linear solve. The faster specialized [range-six lift](../local_lift_comparison/pump_gaussian.md) at unit gain took 0.128 CPU seconds at 256 sites with 0.00463 peak on its own 37-interval grid. Its zero-gain counterpart missed the target. The methods have different clocks and these earlier timings provide context only.

**Where the efficiency comes from.** All three systems use $B^*\{X,Bv\}=B^*\mathcal L(X^2)$ with a global projection. A short operator train can carry the shared bit across many cuts. The pump uses a signed Gaussian root chart for the same physical Fock-space equation, verified against dense matrices for noncommuting jumps. That chart needs quadratic storage and dense cubic basis changes. The [unseeded spatial MPO control](pump.md) at 64 sites from time 4 to 4.5 met the target with a 0.00909 upper error but took 157 s. The speedup in the Gaussian comparison depends heavily on representation.

**Scope.** These finite results show that a large one-channel loss can obstruct a narrow unitary while leaving S-II-P effective. A small loss gives no condition-number or bond bound for S-II-P. Conversely, $m$ independent correlated bit pairs crossing a cut have root Schmidt coefficients that are products of the single-pair coefficients. For the probabilities here the largest squared coefficient is $0.9^m$. A rank-$\chi$ train can retain at most $\chi\,0.9^m$ of the squared norm, requiring $\chi\ge(1-\epsilon^2)0.9^{-m}$ for error $\epsilon$. A single compressible correlation cannot establish uniform efficiency for arbitrary inputs.
