# Adaptive spatial S-II-P across four families

**One numerical policy passed all six direct transfers and all twelve continuous and reconstructed crossing tests.** At $V=.5$, seven-spin A improved from 5.46% peak error with the frozen coupled solver to 0.253%. Nine spins passed the full schedule in 996 seconds. At $V=0$, numerical checks retained the inexpensive one-site evolution through 65 spins.

[Algorithm and controls](METHODS.md) · [Failure analysis](DIAGNOSTICS.md) · [Direct transfers](TRANSFER.md) · [Crossings and bridges](CROSSING.md) · [Reproduction](README.md)

## Results at a fixed 1% target

The table reports **percentages including reference margins**. Each complete path must satisfy $\|Y_{\rm num}-\sqrt{\rho_{\rm ref}}\|_F+\delta_{\rm ref}<.01$ at every scored point. The target is the positive principal root. Scores use the submitted signed state, including opening, conversion, intermediate steps, bath prefixes and deterministic flips. We add the $2\times10^{-6}$ numerical guard to the reference radius and charge both reference margins on a join. We never align phases or replace negative eigenvalues of the candidate.

| Family | Required runs | Worst guarded error | Largest verified reach |
|---|---|---:|---|
| SWSSB, unconditioned periodic ring | Six-site seeded and remote pair to 1 | 0.1426% | 16 sites, pair and iid to 1. Reduced cap also passed seeded and edges |
| S120 | Six-site biased dimers and remote pair to 1 | 0.00961% | 10 sites, biased, fair and pair to 1. Polarized passed at eight |
| Fermion pump | Six-site vacuum .001 → .5 and continuation 1 → 1.5 | 0.1012% | Six sites with default resources. Exploratory caps passed 16 sites from 1 to 1.5 and 4 to 4.5 |
| Crossing, $V=0$ | 5, 7, 9 spins, A and all twelve B times to 1.2 | 0.0185% | 65 spins, 0.05174% guarded, bond four |
| Crossing, $V=.5$ | Same grid | 0.4157% | Nine spins, bond 80. Larger attempts remain unverified |

![Signed global root error, largest stored bond and matched zero-coupling timing](crossing_data/crossing.png)

Lines give raw continuous A errors. Markers include each independent B reconstruction from its own A input. The vertical dotted line marks $\ln 2$. Time bars give the median and range over three alternating repeats.

The [bridge study](CROSSING.md) joins two independently prepared halves at exposure $1/8$, early and at the crossing, with both couplings and five or seven sites per half. All isolated and end-to-end spatial probes passed. At the crossing the four-site CMI loss is **.347767 nats** and the optimal restricted-unitary error is **.337401**. The spatial method's largest raw error during an own-input join was .000190 and the largest guarded preparation error for both copies was .003587. The product-block control also passed but stores exponentially large half roots. The 14-site join tests one added channel. The continuous interacting benchmark reaches nine sites.

## What changed

The frozen one-site projected residual at five spins and time .2 was $5.38\times10^{-5}$ while the physical defect was .126. Refining time eightfold only reduced error from .02655 to .02470. A single exact Schmidt tail already requires at least .01312 error at bond four. At seven spins and time 1.2, a single cut needs at least 28 directions. The old coupled cap was 20. These [independent bounds](DIAGNOSTICS.md) are solely diagnostics.

The solver tests exterior invariance and the projected residual of the **sum** of predicted velocities. On a failed test or a general Liouvillian MPO it solves the coupled projected Sylvester equation in an orthonormal Hermitian two-site frame $B$. Cold MINRES includes retained and new directions together. TT-SVD selects ranks on individual cuts. Failed compression and excessive time curvature trigger different retries.

```text
Start from the supplied signed MPO or open support using short physical channels.
For every checkpoint, advance the previous accepted MPO.
    If the one-site trial passes the numerical checks, accept it.
    Otherwise use the coupled solver for the remaining evolution.
        Build the frame at each RK stage and project the physical source.
        Solve B*{Y,Bv} = B*L(Y²), remove radial motion and round the velocity.
        Retry lossy compression with a larger cap, or reduce h for excess curvature.
        Retract, normalize and record each accepted state and all work.
For a finite channel, test the jump-generated span and the one-site space.
    If neither works, solve the projected finite increment by Newton corrections
    for involutory conjugations, or integrate the exposure explicitly.
Score the signed trajectory with a separate physical observer.
```

[Implementation details](METHODS.md) include resource guards, stopping conditions and the jump-generated projection. Short contraction arms are bounded at four sites each. Longer chains use factorized MPO sweeps. There is no full-chain operator export in the numerical kernel, model-specific rank schedule, parity record, Gaussian state update or observer feedback.

## What survived comparison

* **Coupled rank growth.** Seven-spin A at caps 20, 32 and 48 gave peaks of 5.56%, 1.11% and 0.253%. The successful path actually stored 40. The held-out rotated, nonuniform seven-spin test peaked at 0.2714%. [Error, bond and work curves](accuracy_data/controls.png)
* **Matrix-free contractions and reuse.** On seven spins through .2, bounded tiles reduced median A time from 18.15 to 2.46 seconds. Reusing generator factors saved setup work while rebuilding the changing frame. Shortening Krylov solves to 12 iterations failed. Jacobi scaling increased work, and damping worsened original-equation residuals.
* **Projected finite increments.** At the five-spin critical B layer, explicit RK4 needed 160 forces and 1.422 seconds. The implicit solve needed eight and .083 seconds. Both pass on the same input. [Three-repeat ranges and component costs](crossing_data/profile.csv)
* **One-site prediction.** At 65 spins the adaptive median was 22.58 s [20.29, 22.60] versus 22.36 s [16.76, 26.83] frozen on this machine. Both exceeded the earlier 13.69 s timing. The same-machine comparison shows little extra cost.

## Remaining limits

At nine interacting spins A took 378 s, B took 618 s, and independent observation took another 22.5 s. The solves consumed 905 s. Peak work bond was 720 and the largest frame had 92,160 coordinates. Of 393 coupled corrections, 131 missed the inner tolerance, all in B. The maximum negative-part norm was .000987. The global accuracy check is essential. At 17, 33 and 65 interacting spins, solver workspace or time ran out and the independent split reference only certified short prefixes. [The cap ladder](RANK.md) shows the cost of growing the spatial basis.

Only nine of 22 larger transfers passed with primary resources. [Exploratory resource changes](TRANSFER.md) were selected after inspection. For example, the 16-site pump from 4 to 4.5 missed at cap 20 (1.008%) and passed at cap 24 (0.605%). They remain separate from the frozen comparison. The specialist legacy routines and small exponential full-core controls were faster on the six-site transfers. The improvement over failed spatial baselines is verified reach. This study does not establish uniform efficiency at increasing size.

All [39 compatibility paths](legacy/README.md) reproduced their original 1,215 scored endpoints. The two historical failed controls reproduced separately. The [146 tests and fresh-output audits](README.md) cover physical generators, fermionic signs, direct solves, probes, signed errors, clocks and backend isolation.
