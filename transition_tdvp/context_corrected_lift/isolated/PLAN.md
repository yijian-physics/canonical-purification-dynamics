# Isolated Test A plan

## Primary and published extensions

Run the unchanged `interior.trial` on 576 primary inputs in four shards, the twelve published refined inputs with high loss, all 64 field rows, and the two short controls with seven sites at V = 64. These comparator runs started during development. Their launcher `baseline.py` has SHA-256 `1eca70e4d662bbc5e643bb360ae4e7c78ec2df91d293c3f7872c12d2af716d12`. Hash the submitted tensors again before running any new method. Record the first ranked result including stops. Keep the historical 16 s retries out of this inventory.

Add twenty symmetric two-copy bridge controls, n = 5 and 7 per copy, respective V grids {0, .25, .5, 1, 2, 4} and {0, .5, 2, 4}, t = .01 and p = 0, .5. Use the published width-four and width-six partitions. Only the observer may use exact orthogonality. The input conversion, two margins and half-chain export checks follow the prior joins study.

## Held-out interacting inputs

Before new-solver validation, fix the following 48 distinct physical probes. Use n = 5 and 7. For V = 18, 42, 83 use t = .16 and 1/V. For V = .7 and 1.7 use t = .008. For each use p = 0, .45, .5. In that nested order use seeds 812340 through 812387. Independently conjugate each site by a random complex unitary from QR, conjugating the probe too. The incoming MPO encodes the principal root in that physical basis. No seed, product rotation or unrotated operator is available to solvers.

Grade all probes. Separately report moving (root displacement ≥ .02), overlapping (principal-root Hilbert-Schmidt overlap with its conjugate > .0001) and low-loss (width-four loss ≤ .0001 nats) inputs satisfying all three conditions. Split Vt ≥ 1 from early or moderate evolution. This does not imply strong operator entanglement. Repeat V2 and combined twice per held-out case with one fresh process per arm and alternating order. Require replay agreement within 1e-7 and the same guarded decision. Compare paired timings only where both pass.

## Accounting

Use the parent study's frozen success thresholds. Record the primary V2 and combined, single-context, fixed 4/6 and 6/8 V2 controls where proper and ranked. As previously, omit wide controls for seven-site halves at V ≠ 0 for memory. A first update has no correction history. Keep numerical pre-cut errors apart from exact-input errors and post-cut errors. Resolve missed displacement in the **original** training span, for the same selected W and largest queried R, and additionally the actual selected V2 training span where it differs.

All arms get 4 s for n = 5,7, 8 s for n = 9 or 20 s for the bridge, a 2048 MiB process guard and single-threaded double precision. Input conversion and observation are timed separately. Check input and all accepted endpoints against .01 including 2e-6 per input and reference margin. A nonpass stays in the denominator. Loss < .1 and > .0001 is intermediate. The original lift has cap 32 for split bonds. Report imported and exterior bonds separately if they exceed this value. Do not truncate shared inputs before a solver call. Use actual solver timings under shared load as cost observations. Make no speed claims on the main grid.
## Extra checks before validation

Count a strict stored-cap variant disqualifying any lift output with an inherited exterior bond above 32, and a variant also requiring the shared input to satisfy the cap. Rerun all incomplete primary ranked calls under 16 s as separate supplemental attempts, preserving every first outcome. Launcher `retry.py` has SHA-256 `f85dbfa48af89c669f7a9ef4beff308f1c0d5b89d3eabea04449192b84318d1d`. Smoke checks for the measurement code used published (7, 0, .2, .5), (5, .25, .2, .3), (7, 64, 1/64, .5), and seed 123 product basis changes.
