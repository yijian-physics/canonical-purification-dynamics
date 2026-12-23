# Local unitary lift versus optimized S-II-P

**Fermion pump update.** The [Gaussian pump experiments](pump_gaussian.md) extend the original marginal-root study below. Two connected fermionic circuits now pass 1% through time 8 at 256 sites with onsite gain. The original Procrustes and S-II-P numbers below retain their original settings.

**The marginal-based local unitary lift met a 1% global signed-root target on dephased S120 with fixed, bounded windows as the chain grew from 8 to 12 sites.** With a five-site unitary, seven-site fitting region and spatial bond cap four, its peak errors through time 8 were 0.005070, 0.006807 and 0.008322. On twelve sites it used 1.88 CPU seconds and 55.5 MiB peak memory. An amplitude-only lift on the same grid reached 0.008799 in 1.89 CPU seconds and 60.7 MiB, using the current amplitude for every local fit. Optimized S-II-P reached 0.002748 at the same regular bond cap in 9.73 CPU seconds and 364 MiB. On the SWSSB ring, the fermion pump and original S120, S-II-P passed at sizes where the tested bounded-window lifts missed. [S120 study](spin.md) · [Fresh-process costs at twelve sites](results/timing_spin_n12.csv)

## Matched physical examples

The table compares two inputs to the original local unitary fitting rule. The amplitude-only lift derives every marginal from the evolving amplitude. The physical-data lift receives the channel marginals described below. W counts physical sites touched by the doubled-space unitary. R counts physical sites used to fit it. Both methods start at the same physical time and preparation, use the same boundary conditions, and are scored against the same principal square root. Each entry is the **largest observed global signed-root Frobenius error through time 8**, or its evaluated upper endpoint for a large pump. The separate trajectory meshes include the opening and early transient. The comparison file also gives both peaks on coincident observation times without interpolation.

| Model and regime | Sites | Lift W / R | Regular bond, lift / S-II-P | Amplitude-only lift | Physical-data lift | S-II-P |
|---|---:|---:|---:|---:|---:|---:|
| SWSSB absorbing, α = 0.15 | 20 | 3 / 5 | 20 / 20 | 1.41533 | 1.01376 | 0.004444 |
| SWSSB absorbing, α = 0.30 | 20 | 3 / 5 | 20 / 20 | 1.41537 | 1.11705 | 0.007082 |
| SWSSB near transition, α = 0.44 | 20 | 3 / 5 | 20 / 20 | 1.41597 | 1.12500 | 0.008037 |
| SWSSB active, α = 0.80 | 20 | 3 / 5 | 20 / 20 | 1.27216 | 1.04254 | 0.003212 |
| Fermion pump with a dark orbital | 12 | 3 / 4 | 24 / 24 | 1.42556 | 1.42604 | 0.005314 |
| Fermion pump with independent onsite gain | 64 | 2 / 3 | 16 / 16 | 1.41437 | 1.41337 | 0.007814 |
| Original S120 | 10 | 8 / 9 | 8 / 8 | 0.02204 | 0.05975 | 0.007545 |
| S120 with onsite dephasing | 10 | 5 / 7 | 4 / 4 | 0.007235 | **0.006807** | 0.001522 |
| S120 with onsite dephasing | 12 | 5 / 7 | 4 / 4 | 0.008799 | **0.008322** | 0.002748 |

The ring starts from the uniform odd-parity ensemble. The finite ring at α = 0.44 samples the reported bulk transition. Both vacuum models start at time zero. The S120 amplitude-only entries use bonds-first ordering. The S120 physical-data entries use layers in the original model and onsite-first ordering with dephasing. On the pump, a unit-rate independent onsite gain removes the dark orbital. On S120 the detuning is unit-rate independent onsite dephasing. The lift opens rank through its first physical channels. S-II-P uses its separate positive opening followed by projected Sylvester–MINRES evolution. The ring rows above use exact split-channel fitting-region probabilities obtained from a whole-chain population calculation, which gives the narrow gate accurate local data at exponential auxiliary cost. The large-pump rows use bounded regional caches. The dephased S120 rows use exact local channel data and a preselected 21-sweep physical time grid independent of S-II-P. [Ring model](https://arxiv.org/abs/2605.29113) · [Pump and Eq. S120](https://arxiv.org/abs/2610.18983) · [Complete paired data](results/comparison.csv)

![Signed-root trajectory errors for both algorithms on matched finite chains](trajectories.png)

For each panel, both lift curves use the same W/R, cap and physical channel order. The dashed curve extracts its local physical information from its incoming amplitude. The solid green curve obtains that information from the physical channel. The plot uses ten-site rings and spin chains and eight-site pumps to display both critical and detuned trajectories with matched local controls. The table includes larger tests and additional widths. The large-pump journals retain both endpoints of each Gaussian-reference error interval.

## What each lift step computes

For an elementary finite channel supported in a fitting region, let $p_R$ denote the incoming physical marginal and $q_R$ its channel update. Vectorize their positive square roots with one physical–ancilla pair per site. Unfold each vector into a matrix whose rows index the active window, giving $P$ and $Q$. The fit minimizes $\|UP-Q\|_F$ over active unitaries, with the repository’s identity regularization of $10^{-12}$. The implementation computes a polar factor on the numerical span of $[P,Q]$ and extends it by identity elsewhere. It applies that unitary to the **current full-chain amplitude** $A$, splits the updated block at the requested bond cap and normalizes the center. This reuses the repository’s original Procrustes and gate-application arithmetic. Its largest local physical eigensolve has order $2^R$. [Original lift](../../local_cp_large/local_cp_large.py) · [Shared Procrustes arithmetic](../../local_cp_large/procrustes.py) · [Channel-step adapter](core.py)

The input to the fit matters. The **physical-channel** version uses local channel marginals of the scheduled physical dynamics. S120 obtains these exactly from the history of commuting terms. The pump evolves small Gaussian caches with explicit boundary and Jordan–Wigner conventions. Selected whole-chain caches give a data-quality control. The **incoming-amplitude** version uses $p_R=\operatorname{Tr}_{\bar R}(AA^\dagger)$ and requires only the amplitude. These coincide for an exact canonical amplitude. A finite-bond gate trajectory can acquire a signed-branch or purification-gauge error that its physical marginal does not expose. All scores compare $A$ directly to $\sqrt{\rho(t)}$. They retain signs, phases and non-Hermitian components. The independent reference is used for scoring, including in the models where exact physical marginals are supplied to the local fit. [Pump data sources](pump.md) · [S120 local data](spin.md) · [Ring controls](ring.md)

## Where the comparison changes

- **SWSSB.** At twenty sites, supplying the three-site gate with exact five-site fitting data still gives a peak above 1.0 at each rate. Across the same four rates, the amplitude-only lift ranges from 1.272 to 1.416. Enforcing parity and widening the active/fitting windows to 5/7 lowers the near-critical peak to 0.281. At ten sites, a parity-preserving 9/9 fit with cap 32 passes at all rates, with peaks from 0.000400 to 0.000824. On the odd ring the omitted bit is determined by the other nine, making this a near-global control. [Ring comparisons](ring.md)
- **Fermion pump.** At eight sites the 6/7 fit with seven-site physical caches gave 0.8070 at the dark mode and 0.1969 with onsite gain. With all eight sites available for fitting, a seven-site gate passed only for the detuned model (0.007135). Giving the gate all eight sites passed both, at 0.002064 and 0.001040, with the same regular caps as S-II-P. At twelve critical and 64 detuned sites, the narrow physical-cache runs in the table exceeded 1% by times 0.001 and 0.0001 respectively. Their peak lower bounds exceed 1.4. [Pump windows, branch diagnostics and timings](pump.md)
- **S120.** At ten critical sites the 8/9 lift from incoming marginals peaked at 0.02204 and ended at 0.00679. A terminal-only test would have missed the transient failure. An incoming-marginal fit with a nine-site gate and ten-site fitting data passed at 0.003562. The dephased model supports shorter windows. At ten sites, a 6/8 physical-data lift on the S-II-P mesh even reached **0.000916**, compared with **0.001522** for S-II-P at the same cap. That wider lift used 7.52 CPU seconds, close to the 7.26 CPU seconds for S-II-P. [Spin trajectories](spin.md) · [Ten-site timed comparison](results/timing_spin_n10.csv)

## Runtime and memory at the same target

These single-BLAS-thread, fresh-process replays omit scoring and snapshot storage. The scored journals establish the global accuracy of each configuration. The native lift below uses fixed windows 5/7, regular cap four and an independent, predetermined time grid. S-II-P uses its published adaptive controller and regular cap four. Each timed run reproduces the number of completed steps and projected actions or unitary gates in its respective scored journal.

| Dephased S120 | Peak signed error | Wall seconds | CPU seconds | Peak RSS, MiB | Work through time 8 |
|---|---:|---:|---:|---:|---|
| N10 amplitude-only lift | 0.007235 | 1.54 | 1.54 | 60.7 | 399 gates |
| N10 physical-data lift | 0.006807 | 2.13 | 2.03 | 55.4 | 399 gates |
| N10 S-II-P | 0.001522 | 8.78 | 7.26 | 289.5 | 598 projected actions |
| N12 amplitude-only lift | 0.008799 | 1.89 | 1.89 | 60.7 | 483 gates |
| N12 physical-data lift | 0.008322 | 1.91 | 1.88 | 55.5 | 483 gates |
| N12 S-II-P | 0.002748 | 9.89 | 9.73 | 364.1 | 702 projected actions |

The N12 lift used about one fifth of the CPU time and 15% of the peak RSS at the shared 1% target. A gate and a MINRES action have different costs. Each time was measured once on a shared host. The smaller CPU measurement at twelve sites than at ten illustrates the variability of individual timings. For the ring and large pump, bounded-window lift times correspond to trajectories that exceeded the target. A speed ratio at matched accuracy is available for dephased S120. [Ten-site measurements](results/timing_spin_n10.csv) · [Twelve-site measurements](results/timing_spin_n12.csv) · [Commands and data layout](reproduce.md)
