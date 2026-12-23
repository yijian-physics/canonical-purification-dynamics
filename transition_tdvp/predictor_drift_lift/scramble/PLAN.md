# Test B protocol

[Parent plan](../PLAN.md) · [Published frames](../../adaptive_support_bond_lift/scramble/frames.py)

Freeze one adaptive support, rank and predictor policy across the entire campaign. Re-run both unchanged comparators on every previously published exposure before or alongside development. The comparator module is `baseline.py`. Hold all new seeds and all new solver calls until the parent freeze.

## Inventory

Re-execute the eight primary preparation and mode combinations, seeds 120197–120201 (120215–120219 on the padded eleven-site preparation), nested depths 0, 1, 2, 4, 8 and 16. Use the published probe, four-site interior partition and six-site bridge partition. Keep each seeded sequence together with its own repeated baseline. Keep 208 additional published inputs separate. These cover two spectator SWAP pairs, 36 original nine-site interacting rows, the prior 162-row transfer panel and six farther-out controls at V=3.25.

Reserve independent seeds 709381, 709382 and 709383 for validation. At all six depths run the nine-site examples with (V, t, p) = (3, .175, .12) and (3.25, .01, 0) in both change and preserve modes. Also run the seven-site early change, original eleven-site padded preserve, farther-out controls for padded seven and nine (V=3), and sixteen-site low bridge preserve. Repeat the V=3.25 farther-out controls at depths 0 and 16. This adds 168 exposures.

Use fresh published Adaptive and ranked.Policy() on the actual expose path, then joint on each input. Cache the exact incoming nine-site tensors if separate processes produce another gauge. Verify the input bytes against the paired comparator before each call. On the first seed per preparation and mode of each panel, at the smallest and largest depth, compare the two cold factorial controls (`predict` and `drift`) against joint and published, with no correction memory. Keep both actual pre-cut and numerical-input errors, local support diagnostics, rejected work, cuts and solver costs. Separately reconstruct the target in a common gauge on representative strong and early seven-site sequences and both nine-site preparations at those endpoints. Use an exact-column polar fit for the offline reference. No observer quantities enter the policy.

## Scoring

Double precision, one BLAS thread, 2048 MiB watchdog and four seconds per exposure. Include initialization, all accepted and rejected trial work, correction and compression. Charge every first attempt and score every physical checkpoint. Use the published guard of 2e−6, plus conversion and 2e−8 and another 2e−6 for bridges. Require signed error with all margins below .01. Tabulate memory, numerical exceptions, budgets and accuracy separately. Compare actual gate and fixed-partition CMI in nats, motion, optimum and spectra. Require geometry and motion drift below 2e−7 and spectrum and preserved query marginal drift below 1e−10. Keep any row with a realized query including rejected trials intersecting the nominal preservation region, withdraw that preservation claim and use the farther-out disjoint panel. Keep preallocation refusals separate.

The primary release test requires 240 paired comparisons with at most 12 formerly passing cases lost, net coverage at most 12 below the fresh adaptive lift, and aggregate joint solver time at most three times fresh adaptive on the same 240 inputs. All cost plots describe charged first attempts under variable load. No relative speed claim will use concurrent timings. Cold probes cannot establish value from drift feedback.
