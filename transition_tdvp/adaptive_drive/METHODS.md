# Matched compression experiment

## Design

The [frozen grid](data/plan.json) reuses the first four physical schedules of the [interlayer study](../noncommuting_drive/README.md) at `b94ba1e3cd0db2ee7fab7600dba27ba12b0210a3`. The open chain has 11 spins. Both independently loaded inputs use preparation time $\ln 2$. The preparation and drive use $V=0$ (`11b`) or $V=0.5$ (`11d`). Each of five sweeps visits $(j,j+2)$ for $j=0,2,4,6,8$. A bath map conjugates by $X_j X_{j+2}$ with probability $p$ and otherwise applies the identity. The probability is independent of preparation time.

The pulse on three sites starting at $a=0,2,4,6$ after sweeps 1 through 4 is

$$
U=\exp(-i\pi V Z_a Z_{a+1}/8)\exp(-i\pi Y_a Z_{a+1}Y_{a+2}/4).
$$

The $YZY$ factor acts first. Both preparations experience entangling kicks at events 6, 12, 18 and 24. Inputs, gate matrices and schedules are SHA-256 checked. [Observer replay](reference.py) regenerated all 120 pre- and post-event principal roots and all four physical logs byte for byte. Only the observer exploits spin parity. No trajectory was restarted from a reference.

## Adaptive rank rule

[Implementation](adaptive.py) · [Numerical kernels](../interacting_scaling/policy.py) · [Lift](../accumulation_control/lift.py)

For a local interval of length $w$, the incoming MPO is in mixed canonical form. After the unitary acts on paired spin indices, TT-SVD runs left to right. At each interior cut take the smallest positive rank

$$
r_i=\min\{r\ge1:\ \sum_{a>r}s_{i,a}^2\le\epsilon^2/(w-1)\}.
$$

Here $s_{i,a}$ are the singular values **at that split**, after previous truncations. The old cap of 32 could override this choice. The new implementation passes the exact physical ceiling $4^{\lfloor N/2\rfloor}$ to the existing splitters. No array is allocated at that ceiling unless the state requires it. On a normalized input the squared discarded weights sum to $D\le\epsilon^2$. After renormalization the displacement is $\sqrt{D+(1-\sqrt{1-D})^2}$. This bounds a split and leaves the error in the proposed bath response unconstrained.

Conversion hermitizes in real Pauli coordinates, right-canonicalizes once and folds rank selection into a forward sweep. Its total tolerance is $\min(\epsilon_{\rm bath},0.0025)$, spread across all ten bonds. All conversion work is timed. The lift keeps the earlier adaptive window, at most six paired sites, the 20-vector exterior fit, context test and polar unitary. Feedback is off. Spatial support and the number of retained fit vectors are distinct from stored MPO bond dimension.

For a kick both solvers use $\epsilon=0.001$, the same direction of split and the same output normalization. The lift uses its real coherent interface. S-II-P uses the interleaved $U\otimes\bar U$ kernel. In [tests](test_adaptive.py) both kernels agree on the same arbitrary complex gate and input. [Offline grading](grade.py) checks every kick against exact dense conjugation of that solver's own incoming approximation. Different incoming approximations need not select the same ranks.

## Cost search

All four trajectories use the same eleven settings. The lift uses per-bath tolerances 0.00003, 0.0005, 0.0015, 0.003, 0.005, 0.008 and 0.012. Each tolerance applies throughout all 25 maps. [S-II-P](projected.py) retains the overlap predictor at small exposure, the published finite-exposure seed, midpoint corrections, local acceptance guards, legacy stopping and the disabled orbit backend. Half mixing uses exposure 20. The variants set the existing numerical scale and the Krylov iteration limit per correction.

| Policy | Scale | Iteration limit |
|---|---:|---:|
| published | 1 | 17 |
| short | 1 | 2 |
| economy | 1.6 | 3 |
| lean | 2.5 | 1 |

The [published solver](../study_b_prepared_siip/solver.py) uses the scale in incoming truncation, correction tolerances, local checks and retry criteria. Every accepted bath requires a projected solve. These are four representative numerical budgets. The resulting minima are empirical upper bounds on the cost of reaching the target. They do not optimize the coherent tolerance, support width, projected implementation or hardware.

[Workers](worker.py) receive generic physical operations, MPOs and numerical settings. Conversion and every attempted update, including discarded proposals, compression and coherent gates, count. Preparation, checkpoint I/O, hashing, offline reference work and grading are excluded. Each worker has one BLAS thread and a 1,200 s solver wall budget. Some workers overlapped. CPU timings are process times and elapsed times include machine contention. Timing differences near a tie are unreliable. Peak RSS is the whole process high-water mark including runtime and logging. Reported peak bond covers accepted post-event states. Conversion and input ranks are listed separately.

[Raw logs](data/runs/) and [grades](data/scores/) are gzip JSON. The [event table](data/events.csv) shows the first trial including all failed attempts. Input is event −1, conversion is 0. The test compares the entire signed root, with no phase or gauge optimization. For $d=\|Y-\sqrt{\rho}\|_F$ use $[\max(0,d-r-g), d+r+g]$, $r=2\times10^{-7}$ and $g=2\times10^{-6}$. The radii are empirical numerical allowances. Every upper bound must be strictly below 0.01 and all 29 operations must complete. A rejection has no output grade. Safe diagnostics after a miss remain visible.

Every qualifying setting has two additional process timings. The [time table](data/timings.csv) retains each measurement. Repeated states must match the original hashes at conversion and at every accepted event. Median full-trajectory CPU time selects each winner. Wall time is reported for the same policy. Search expense and repeats are distinct from the cost of a single trajectory. A [second contraction](audit.py) regrades each winning trajectory in a different tensor order. The maximum discrepancy across 186 grades was $1.23\times10^{-15}$ or less. The timing sweep used 82 worker processes for the 44 configurations and their qualifying repeats.

## Support diagnostic

[Exact window optima](data/floors.csv) · [Computation](floor.py) · [Matched cap replay](data/caps.csv)

For exact incoming and outgoing purifications unfolded with paired window indices as rows, let $X=Q_XR_X$, $Y=Q_YR_Y$. The distance $d_*=\min_U\|UX-Y\|_F$ is evaluated by the polar factor of $R_YR_X^\dagger$. The independent squared-distance check is $\|X\|_F^2+\|Y\|_F^2-2\|YX^\dagger\|_*$. Subtract $2r+10^{-9}$ for root and numerical allowances. Any smaller contiguous unitary embeds in a six-site unitary. All six-site shifts containing the active pair are included.

For incoming error $e$ and post-unitary split displacement $\delta$, the next error is at least $d_*-e-\delta$ by unitarity and the triangle inequality. Even the loosest tested split has $\delta<0.012001$. A lower bound above $0.032001$ therefore precludes both adjacent grades passing. This is a restriction on a single supported unitary followed by a small split. Multiple gates with larger combined support, changes of purification gauge or nonunitary updates are outside that inference.

The cap replay varies the two affected ranks at event 12 of the 0.0015 lift, always starting from the same saved pre-kick MPO. It is a one-step diagnostic and never replaces an event in the cost study.
