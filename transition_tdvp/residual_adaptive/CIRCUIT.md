# Separating support, gate depth, prediction and stored bond

These are offline, single-bath diagnostics. None counts as a trajectory pass. The solver cannot read the probes. Oracle rows deliberately give a circuit both the independent positive output root and the archived best window position on exact input. This measures expressivity under favorable conditions. The three tests use the same signed Hilbert–Schmidt distance without alignment.

## Factorized gates

Use an orthonormal Hermitian coordinate frame on each doubled site. A real orthogonal matrix there extends complex-linearly to a unitary in doubled spin coordinates. With window rows and exterior columns, the optimum is the Frobenius residual of the polar fit to the two unfolded states. Separate thin QR decompositions eliminate the large interior bases. For exact input the recalculated optimum agrees with the archived independent support oracle to within 1e-7. The quoted values below are central estimates.

1. In `circuit.csv`, three-site gates occupy disjoint triples in each layer with shifts 0, 1, 2 in sequence. Start from identity, fit depth three and extend the fitted circuit to depth six with identity layers. Each depth has one forward and one reverse polar sweep. With the prefix state X and the target Y pulled back through the suffix, update each gate to the polar factor of Y Xᵀ + 1e-8 G_old. Carry both environments through the sweep by undoing old gates and applying new ones. No intermediate TT compression enters the fit.
2. In `circuit_schmidt.csv`, the left-to-right sweep rotates the leading left Schmidt vectors on g sites into the subspace with the first site zero. The next gate uses the all-zero prefix branch to choose its basis. All other branches are retained in the state. Perform this procedure for both input and target. A polar fit on the final g sites connects the circuits, then the target disentangler is reversed. This takes 2(w−g)+1 overlapping gates on a window of width w. Test g = 3, 4, 5 separately. The largest gate is 1024 by 1024. A width-11 fit on eleven spins is still a whole-chain operation.
3. Both tables compare the same uncompressed state with two TT rounding policies. The per-cut squared allowance is 0.0015² divided by the number of cuts. Keep the shortest sufficient prefix of Schmidt vectors subject to cap 32 or 1024 and normalize the final center. The latter cap permits full spatial rank here. At N=13 the exterior of each left-anchored window is held in a shared four-dimensional isometric frame, with its internal decomposition unchanged. The other cases use all physical cuts. The diagnostic contracts dense state vectors in a shared exterior basis. This still costs exponentially in window width and does not establish scalable time evolution.

Columns `width, span, depth, gate_size, full_chain` describe gate support, `chi` measures the stored output and `unitarity` is the maximum gate Frobenius defect. `drift` checks the norm on fresh application. `seconds, cpu` include the fit and its application check, cumulative across warm starts, with `split_seconds, split_cpu` separate per rounding. These timings omit construction of the independent target, baseline replay and exterior preparation. `rss_mib` is a process high-water mark. Do not compare these figures with end-to-end solver times.

`incoming=baseline` replays tail1500 through the preceding event, including any earlier misses. `in_error` measures that incoming error. `target=local` uses a six-site causal marginal-response prediction on the baseline state with a centered eight-site fit. `optimum` and `fit` refer to the designated target, while `pre` and `post` always compare to the positive root. `best_exact` is the archived minimum over positions on exact input. `compression` is the displacement caused by rounding.

## Representative strong-bath results

At V=0.5 and p=0.5 these exact-input oracle errors are fractions. The last two columns use g=5 and cap 1024.

| N | Event | Width | Unrestricted | Brickwork depth 6 | Schmidt before | Schmidt after |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 2 | 6 | .003706 | .199739 | .003706 | .003802 |
| 9 | 23 | 9 whole | 0 | .171450 | <.000001 | .000825 |
| 11 | 3 | 8 | .003715 | .228262 | .003715 | .003855 |
| 11 | 27 | 10 | .015534 | .267543 | .015536 | .015561 |
| 11 | 27 | 11 whole | 0 | .265658 | <.000001 | .001004 |

The shallow circuit can fail even where the support is sufficient. At event 27, width ten fails even with the unrestricted optimum. With the already inaccurate tail1500 input at that event, the same width has a floor of .194667 and a g=5 fit of .249951. At N=9 event 3 the causal width-eight Schmidt probe has .077517 pre-compression error versus .003709 using the oracle target on the same incoming state. Both target quality and the incoming error matter.

## Reproduction

Use the same single-thread environment as the main experiment, with independent reference roots in `$DRIVE_WORK/roots`. Run from the repository root.

```sh
python3 -Bm transition_tdvp.residual_adaptive.circuit_check run
python3 -Bm transition_tdvp.residual_adaptive.circuit_check data
```

The first command writes the circuit tables. The second checks the archived rows and runs a small synthetic test of unitary action, inversion, fitting and TT rounding. Running with no arguments executes only the synthetic checks.

At N=13, V=0, p=0.5, event 3, both eight- and ten-site windows beginning at site zero leave a genuine exterior. The g=3 Schmidt circuits achieve errors below 1e-6. The same windows with depth-six brickwork give .211417 and .073210. This is a single-map check with a favorable target. A width-twelve dense probe would already need 512 MiB per real state with the four-dimensional exterior, beyond this diagnostic's memory allowance for multiple live vectors.

## Online solver audit

`circuit_online.csv` separately replays the actual low-rank span solver on the N=9, p=0.5, D=75 runs. For events 1, 2, 3, 23 and 24 at each coupling, start either with the independently evolved exact input and zero defect or with the solver's saved state and packed defect. Record the last accepted prediction and the state before and after the solver's own two-block compression. The reference is used for scoring only. Compute the one-unitary floor on the union of the accepted supports, since all accepted gates precede compression. A carry has a zero-width identity update with no prediction. The ten online replays reproduce the saved outputs to within 1e-9.

Eight of these ten sampled online events used the whole chain. At V=0 the exceptions were event 3 with width eight and event 24 with no update. At V=0.5 the online errors before and after compression were .000191116 and .000194743 at event 2, .000133409 and .000139421 at event 23. Thus the causal solver avoided the two observed failures in these probes with the aid of whole-chain support. These tests give no evidence of a fixed local support guarantee.

Run the following after generating the positive roots and the two `9{b,d}half-75-lift-full-1` checkpoints under `$DRIVE_WORK/block`.

```sh
python3 -Bm transition_tdvp.residual_adaptive.circuit_online
```
