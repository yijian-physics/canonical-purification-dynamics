# Isolated A validation

[Parent policy and release plan](../PLAN.md) · [Prior grid](../../adaptive_support_bond_lift/isolated/PLAN.md) · [Published generator](../../context_corrected_lift/isolated/inputs.py)

## Replication

Treat all 830 published rows as development or replication. Retain 576 main probes, 12 high-loss interiors, 64 strong fields, two transients, 20 joins, the two rotation sets of 48 and 36, and the 72 previous interacting cases. Rebuild each with the original independent preparation and bath, input digest, operator rotation if applicable and central probe at zero-based `N//2−1`. The quarter-exponent probability `(1−exp(−1/4))/2` is fixed for exposure 1/8 regardless of bath probability. Execute fresh adaptive and ranked comparators on these rows before any new validation. Their launcher SHA-256 is `a745a90406cb39c15bb483aba56db37fe2b438737220384192233925da059589`. Use the original adaptive defaults and the default ranked exposure, accounting separately for orbit and projected solves. Compare joint on every row. Only validated matching tensor digests are admissible.

## New physical inputs

Hold back 72 unique seven-site interacting probes. In nested order take

- `V` in (1.08, 1.31, 1.53, 1.72)
- `t` in (.59, .695, .785, .875, .935, 1.08)
- `p` in (0, .027, .285)

Number these 0–71. Use the original basis on even indices and the existing product rotations seeded by 612980 plus index on odd indices. Rotate the physical map and purification together. These parameters bracket the previously difficult high-loss region and extend across the bath. Reserve all of them until the policy freeze. Execute the same fresh comparators. No selection by post hoc errors.

On **all 12 high-loss interiors and all 72 holdouts** run the complete factorial at matched 6/6 with adaptive split tiers. Run that stage before the new adaptive validation. The fixed baseline overrides only the first/next window choices to obtain one 6/6. Also measure all four arms adaptively. Explicitly run predictor-only and feedback-only even when the correction memory is cold. Evaluate common-gauge target and outside-span errors using the production proposal on the original centered input as an independent diagnostic. Keep the numerical exterior basis complement and verify the true-target fit by an offline polar, exposing no reference data to production. Compare against the exact and numerical incoming amplitudes before compression. Measure signed error at the normalized endpoint separately. Report selection, rank, scratch and timing.

## Scoring and acceptance

Require every checkpoint error plus the published margin below .01, including conversion, rotation and join rules. Use the fixed four-site CMI bins in nats, low ≤.0001 and high ≥.1. Keep both fixed and attempted windows. Count every incomplete or over-time call as a miss. The budgets in seconds are 4 for five and seven sites, 8 at nine and 20 on joins. Use one BLAS thread with double precision and a 2048 MiB process watchdog. Time input generation and observation separately. Concurrent elapsed totals only test cost ceilings. Make no inference of speedup.

Require all 68 primary low-loss cases, no more than 3% paired primary regressions, net primary loss no larger than two percentage points and total main joint solver time at most three times the adaptive baseline. Require ≥24 new eligible cases with `d6 + margin < .01`, motion ≥.02 and positive-root flip overlap >.0001. For all eligible cases, require median paired joint/adaptive exact-input pre-cut error ratio ≤.95 at matched 6/6 with at least two thirds strictly improving, and a median paired ratio below one under adaptive selection. A missing or over-time eligible call on either side fails this transfer check. No decision here substitutes for the parent tests on drift, cost, transfer and integrity.
