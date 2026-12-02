# Fermion pump with the common S-II-P driver

The physical-site adapter now uses the same projected Sylvester solver, embedded time integrator, bond controller and conditional sign checks as the other two models. The pump evolves from the physical vacuum. Only the root `X` is stored; the generator contracts `L(X²)` directly into the tangent coordinates. No independently evolved density, exact trajectory, covariance solution or reference root enters a smooth time step.

The critical model has adjacent creation jumps `c†_j+c†_(j+1)`. The off-critical control adds independent jumps `sqrt(gamma)c†_j`, with `gamma=1`, on every site, removing the dark orbital. Both use open boundaries and unit adjacent-jump rates. The physical convention, finite vacuum opening and independent Gaussian reference are inherited from [the off-critical pump implementation](../offcritical_siip/pump.md).

## Implementation

At every stage, `pump.Adapter.force` builds the real physical two-site Hermitian tangent frame `B` and contracts

```
K v = b,    K v = B* {X, Bv},    b = B* L(X²).
```

The common matrix-free GMRES solves this equation using relative residuals. The default pump initial guess is built from moments of the **current numerical root**, using the physical one-particle rate matrix. It is a model-specific inexpensive predictor, not an exact-time oracle. Removing that predictor leaves the generic previous-force warm start. Product-metric preconditioning is an explicit optional ablation. Force assembly removes the radial component and rounds in real Pauli coordinates to preserve Hermiticity.

Rank opening is separate: a short physical finite-channel calculation at the initial vacuum chooses its positive branch. Its Givens-gate truncation bound is passed to the common bond controller. After that opening, integration advances the projected root velocity in square-root time. For the critical model an optional projection preserves the known empty dark orbital; it is disabled when onsite gain pumps that orbital.

Conditional sign checks use normalized two-site partial traces of `X` at the left, middle and right of the chain. A negative local spectrum gives a lower bound on global negative-root weight. Passing these probes does **not** establish global positivity. The final driver separates the sign tolerance from the local integration tolerance and stops immediately if the incoming accepted state already violates the sign budget. This prevents repeated step-halving against a pre-existing sign defect.

## Accuracy and cost protocol

Every accepted endpoint, including the opening and early transient, is independently scored against the positive root. Small cases use a dense root; larger cases use an independently constructed physical-site Gaussian Schmidt reference with its export-error interval. These observers never accept or reject a proposal, change its bond, alter its step, initialize its force or replace its stored root. The target is the **maximum signed Frobenius root error along the entire accepted path**, not the terminal density error. All complete matches additionally reach the requested horizon. Accuracy between stored endpoints is not certified.

The local embedded `atol` is varied to find complete paths below global targets `1e-3` and `1e-2`. `pump_matched.csv` selects the cheapest measured qualifying run per size, physical model, horizon and ablation. A prefix that stays accurate before exhausting its time budget is not a match. Evolution and observer wall times are separate. Timings are shared-host observations with one BLAS thread per process; small differences are not reliable speed ratios.

The primary horizon is `T=8`; additional long-time tests extend through `T=24`. Stored journals contain every accepted and rejected receipt, all force-stage counts and exact settings; NPZ files retain selected roots for independent replay. `pump_summary.csv` also reports projected dimensions, matvec counts and explicit historical controller settings.

## Results and minimal components

Four-site critical and off-critical paths with the final driver, local `atol=1e-4` and sign budget `1e-3` reach `T=8` with maximum global signed errors `3.10e-4` and `3.15e-4`. Extending both to `T=24` preserves those maxima, with terminal errors `1.56e-6` and `3.12e-5`. Their terminal errors are smaller, so terminal-only validation would understate the trajectory error.

For eight off-critical sites a lean configuration reaches `T=8` with signed maximum `2.2044e-3`: one Krylov direction per stage, relative solver tolerance `1e-3`, storage ceiling 16, work bond 24 and local `atol=1e-3`. It takes 51 accepted steps and nine retries. Tightening the local tolerance to `3e-4` reaches a signed maximum `8.90e-4` through `T=8`, with 82 accepted steps and 39 retries. This path initially exhausted a 100-second budget at `t=1.726`; a cold restart from its saved numerical root, retaining its actual square-root physical clock, completes the path for 125.8 seconds of total evolution. The reference never initializes the restart. The original censored prefix remains archived separately. A further cold continuation reaches `T=24` with the same `8.90e-4` global maximum and terminal error `7.73e-4`; its complete cumulative evolution costs 190.0 seconds, plus 11.0 seconds of independent reference work. Twelve off-critical sites initially reach `t=1` within their 90-second budget; a continuation from the stored numerical root completes `T=8` with signed maximum `3.1634e-3`, 67 accepted steps and 146.6 seconds of cumulative evolution. Its strict `3e-4` local-tolerance run already exceeds the global `1e-3` target by `t=0.903`. Sixteen-site loose runs exhaust their budgets in the transient. These results establish the stated eight- and twelve-site matches, not asymptotic scalable fixed-global-accuracy pump dynamics.

Matched four-site critical ablations sweep local tolerances `0.003, 0.001, 0.0003, 0.0001`:

* Removing the current-root predictor stalls before `t=0.62` in all four runs, despite retaining the previous-force warm start. This physical predictor is presently essential to practical performance.
* Reusing the accepted BS3(2) endpoint force produces exactly the same scored four-site critical and off-critical trajectories. It eliminates 47 of 204 and 59 of 252 stage force evaluations, respectively; projected matvecs fall from 1,377 to 1,094 and from 2,078 to 1,636. This is a directly validated removal of redundant work, with cache invalidation on bond changes.
* The product metric produces no robust advantage over the identity metric across the measured global targets. It can remain disabled.
* Removing conditional sign probes leaves the benign critical four-site trajectory exactly unchanged. The probes are inexpensive branch-failure detectors, not a substitute for global error assessment.
* A fixed full bond of 16 avoids growth retries at four sites. This is an ablation of controller overhead at a small fully representable system, not evidence that large sizes should use a full bond.
* Heun at local `atol=1e-3` reaches a signed maximum `7.28e-4` with 105 steps. BS3(2) at `1e-4` reaches `3.10e-4` with 49 steps. The complete matched table, including nonmonotone tolerance outcomes and failures, determines cost rather than assuming equal local tolerances imply equal global accuracy.

The critical pump requires more intrinsic bond capacity than the onsite-gain control. At `t=1`, a bond-16 root for 12 critical sites has a single-cut lower error floor `2.31e-3`, so a global `1e-3` target is impossible at that bond. A constructive bond-16 approximation of the off-critical root at the same size and time has signed error at most `8.75e-5`; even 64 off-critical sites have an attainable bound `2.55e-4` at this time. Thus the failure of large off-critical trajectories at these budgets cannot be explained by the instantaneous root representation alone. The remaining overhead includes repeated frame construction, projected contractions, force-rounding errors, time steps and their interaction with conditioning. These attainable bounds are snapshots, not a claim that an entire fixed-bond trajectory meets the target.

## Historical records and reproduction

`ab_*` and `v2_*` records precede the final separate sign-budget and time-first rejection defaults. Missing `positivity_tol` means the then-used sign budget was `atol`; missing `time_first` means bond-first retries. `pump_study.stored_case` makes both choices explicit when replaying them. In particular, the old off-critical four-site `v2_a0.0001_n4_g1` prefix stopped because its sign budget was too tight; the `final_*` replay completes with the stated independent sign budget. Invalid pre-clock-fix pilots and one interrupted malformed serialization were removed rather than included in the benchmark. No missing trajectory was reconstructed.

From the repository root:

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m pytest -q transition_tdvp/unified_siip/pump_test.py
python3 -m transition_tdvp.unified_siip.pump_study --replay lean_a0.001_n8_g1 final_a0.0001_n4_g1
python3 -m transition_tdvp.unified_siip.pump_resume lean_a0.0003_n8_g1 --seconds 180
python3 -m transition_tdvp.unified_siip.pump_resume extended_lean_a0.0003_n8_g1 --seconds 90 --until 24
python3 -m transition_tdvp.unified_siip.pump_study --representation
python3 -m transition_tdvp.unified_siip.pump_verify final_a0.0001_n4_g0 final_a0.0001_n4_g1 lean_a0.001_n8_g1
```

The four focused tests check the separate positive opening in both regimes, the unpreconditioned projected force against the full dense Sylvester equation without a predictor, and detection of a deliberately wrong global sign. The archive verifier validates chronology, endpoint coverage, reported extrema, transactional rejections and selected saved roots. Continuation costs include their full inherited prefixes; the restart provenance records the numerical root and clock reset, and duplicate restart observations are excluded from accepted-step counts.
