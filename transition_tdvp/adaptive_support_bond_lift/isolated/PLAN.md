# Test A isolated design

[Parent decision rule](../PLAN.md) · [Old input generator](../../context_corrected_lift/isolated/inputs.py)

## Coverage and validation

Replay all 758 published inputs. This includes the original 576 probes, 12 high-loss, 64 strong field, 2 transient, 20 unpadded joins, 48 initial rotated, and 36 subsequent rotated controls. Check prior digests and signed endpoint errors for the current lift. Current Revised and ranked calls are new executions. Baseline source SHA-256 `e9692ed54413ef53db7087ea1559e8f2a581ee711a46bc9b54c20004ca8e84d9`. They can run before controller validation. Prior parameters, published error observations and the parent width pilot are calibration. Restrict any adaptive smoke run to prior parameters.

The 72 new interacting inputs remain unused until freeze. Use this nested order with zero-based index i.

- N = 7 and 9
- V = .35, .8, 1.9 and 3.35
- Time = .27, .64 and 1.36
- Bath p = .023, .21 and .475

Use the direct basis at even indices and independent product rotations at odd indices with seeds 521030+i. Rotate root and operator together. Keep the same exposure 1/8 at zero-based sites N//2−1 and N//2. Grade the entire set. Report rescues with motion ≥ .02 and positive-root flip overlap > .0001. Record exact incoming and target operator Schmidt entropy and ranks, plus tails at 32, 48, 64, 80 and 128 at every cut, for all single-chain probes. No observer data enter a decision.

Use the published `feedback.Revised` combined and `ranked.expose` default on every input. Run joint on all inputs. Also run 4/4, 6/6, 6/8, rank only, width only, the .01 trigger and always wide on every 7- or 9-site main probe and all fresh inputs. On seven sites 6/8 clips to 6/6, so one execution serves both. Use current as 4/6. Run the same controls on the twelve high-loss interiors. Do not substitute control outcomes for joint failures. Charge all attempted fits and splits independently. Keep equal physical allowances (4 seconds at 5 and 7, 8 at 9, 20 for joins), single BLAS thread, double precision and a 2048 MiB process watchdog. Scores include setup and exclude independent preparation and observation. No speed inference from concurrent jobs. Fresh timing pairs belong to the parent study.

Use fixed width-four loss in the published nats bins ≤ .0001 and ≥ .1. Calculate geometry also at width six where proper and link every attempted support. Compare exact single-unitary feasibility to pre-cut action. Record post-cut distance and absolute cut displacement separately. The strict signed score at all accepted checkpoints includes 2e−6 per input plus the original conversion margins for joins. Count all stops as nonpasses. Preserve inherited exterior bonds. Report separate sensitivity requiring output or both input and output to meet the split cap. Count gains and losses over the same 576 tasks and the same 72 fresh inputs. Require ≥60 additional primary passes, ≤5% regressions counted over the primary inventory, all 68 low-loss passes, ≥6 net additional fresh passes and ≥6 rescues on appreciably moving overlapping inputs. Report width, rank and trigger decisions separately. Retain all outcomes irrespective of success.
