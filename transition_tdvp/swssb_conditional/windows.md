# Directional buffers and periodic tensor costs

The SWSSB absorption term moves a central defect toward the left. Giving the two conditioning buffers different widths reduces the support needed on the initially uniform odd ring. At 12 sites and α = 0.05, a four-site left buffer and two-site right buffer reach peak signed-root error 0.00884 through time 8. The symmetric three-site buffers use the same nine-site unitary and give 0.0182. The independent-pair input has a different optimum.

## Allocation at fixed width

Each number below is the best peak over left/right allocations at that total physical width. The unitary acts on the support triple and is controlled by the remaining sites in the window. The dense-amplitude calculation uses its incoming signed amplitude to fit every gate and introduces no spatial truncation. It scores every Strang endpoint against the independent continuous-time Markov root. Twelve-site runs use maximum step 0.25 and sixteen-site runs use 0.125. All rows reach time 8.

| N12 preparation and α | W7 | W8 | W9 | W10 | W11 |
|---|---:|---:|---:|---:|---:|
| Uniform, .05 | .03216 | .01926 | **.00884** | .00502 | .00374 |
| Uniform, .15 | .05053 | .03172 | .01135 | **.00503** | .00327 |
| Uniform, .80 | .09453 | .06414 | .03603 | .01531 | **.00156** |
| Pairs, .05 | 1.30856 | .95963 | 1.11799 | .07053 | **.00769** |
| Pairs, .15 | .91268 | .48093 | .82965 | .03773 | **.00552** |
| Pairs, .80 | .31815 | .19058 | .15099 | .03083 | **.00158** |

All allocations were tried at W7–W10. At W11 the equal four-site buffers form the control where the single omitted bit is fixed by total parity. For each of the three uniform rates, the best allocations at W7, W8, W9 and W10 are respectively (3,1), (4,1), (4,2) and (5,2). The pair rows have different optima and larger gauge errors. Each allocation and its full signed and negative-amplitude history are archived. [Twelve-site uniform, α=.05](results/asymmetric_n12_uniform_a0.05.csv) · [Twelve-site pairs, α=.05](results/asymmetric_n12_pairs_a0.05.csv) · [Endpoint scores](results/asymmetric_n12_uniform_a0.05_scores.csv.gz)

At N16 and α=.05 the uniform trajectory needs W12 for 1% among the tested allocations at W11–W13. A 6/3 buffer gives 0.00782 at W12. At W11 the best 6/2 buffer still gives 0.01416. Symmetric 5/5 buffers use W13 and give 0.00970. At that width 6/4 reduces the error to 0.00429. The N16 pair product gives peak 0.667 even for the best of eight tested allocations at W14. W15, with the single omitted bit fixed by parity, reaches 0.00326. [Sixteen-site uniform](results/asymmetric_n16_uniform_a0.05.csv) · [Sixteen-site pairs](results/asymmetric_n16_pairs_a0.05.csv)

## Charge-preserving spatial updates

The two parity sectors of each virtual bond are factorized independently. Truncation pools both singular-value lists and retains the largest values up to the total cap. This preserves the prepared global parity even when singular values in the two sectors coincide. A gate's squared discarded weight and the weight discarded by a change of storage order are recorded separately. For a width W, bond cap χ and fixed physical ordering:

- Folded storage orders the sites as 0, N−1, 1, N−2 and so on. Every wrapped W-site gate then fits in a contiguous segment of at most 2W−1 binary tensors. The full amplitude block on a segment of length g requires up to O(χ²2ᵍ) storage and O(gχ³2ᵍ) work. Short buffers favor this layout.
- Moving the cut keeps each physical gate in a contiguous W-site block. Two nearby cuts suffice during a uniform-width sweep when W ≤ N/2. Relocating the cut by one site carries a boundary spin around the ring with adjacent SWAPs. For a fixed width this adds O(WN) two-site SWAPs per complete sweep. An optional work factor f retains fχ during the swaps, then a single charge-preserving TT-SVD restores χ after all sites have moved. Its extra work is cubic in fχ. This option controls truncation during the move.
- The streamed variant uses the same moving cuts and physical rotations. The fitting marginal comes from left and right double-layer environments meeting at a cut that divides the observed sites in half. Only the MPS center gauge moves in this contraction. For an interval with O(W) storage span its contraction costs O(Wχ³2^(W/2) + χ²2^W), up to integer rounding in the half widths. For a wrapping query in natural order the unobserved gap also contributes transfer contractions.

For the streamed gate, let Lᵢ and Rⱼ be the products of the left and right buffer tensors selected by bit strings i and j, and let Cₜ be the product on the support triple. Stream the exact rows of the central matrix

$$M_{(a,i),(s,j,d)}=\sum_t U_{ij;st}(L_i C_t R_j)_{ad}.$$

The gate implementation draws a reproducible Gaussian test panel with χ+8 columns per charge space and finds the column space by QR. If the unresolved squared norm exceeds 10⁻¹² it takes one additional subspace iteration. It solves the SVD of the projected matrix, keeps χ central Schmidt coefficients, and applies ordinary TT-SVD to the two halves. It records the norm outside the sampled space and the additional loss within that space. The former also includes physical Schmidt weight beyond the oversampled space. On the small-system control the measured squared residual agrees with direct evaluation of the full central matrix. For left/right widths l,r, the leading storage is O(Nχ² + 64·2^(l+r) + χ(χ+8)(2ˡ+8·2ʳ)); temporary row tiles target one MiB with at least one complete left-buffer word per tile. The number of buffer words still grows exponentially in l+r. [Tensor gate](tensor.py) · [Tiled Schmidt projection](stream.py) · [Matrix and trajectory checks](stream_test.py)

The `contracted` implementation obtains the same central matrix actions without constructing its rows. For a right test panel Ω, first form RⱼΩₛⱼ, then multiply by the coefficient table whose rows are (i,t) and columns (j,s). Finish by contracting the result with LᵢCₜ. Reverse these contractions for the transpose action. The gate, charge sectors, random panels and Schmidt truncation are the same as in the streamed-row implementation. At N32, W15, χ40, through time 0.125, this reduced CPU time from 42.85 to 16.26 seconds, with terminal amplitude distance 2.75×10⁻¹³. RSS increased from 91.5 to 114.4 MiB. At W13 and χ32, CPU time fell from 10.27 to 5.81 seconds and RSS fell from 66.9 to 60.7 MiB. [Factored action measurements](results/factored.csv)

The optional minimum-transport cut policy keeps the original clock order. At each gate the admissible cuts lie outside the interior of its window. A circular distance transform followed by backtracking minimizes total edge-spin moves over the full sweep and uses the number of relocations to break ties. It costs O(N²) to plan a new geometry and caches the route. Select it in the trajectory driver with `--seam-policy minimum`. On the N32 early profile with χ32 and 7/3 buffers, it used 1,736 nearest-neighbor SWAPs through time 0.125 versus 3,627 for the two fixed cuts. CPU time fell from 5.57 to 4.84 seconds; RSS rose from 66.7 to 78.4 MiB. Both remained within 0.001 against the independent population reference. For N12, χ16 and W11, the uniform trajectory peak through time 8 changed from 0.003966 to 0.003900 and the pair peak from 0.008710 to 0.008506. Both preparations saw 8,283 versus 7,535 SWAPs and CPU reductions of 2–3%. [Fixed-accuracy cut-policy ablation](results/cuts.csv)

## Backend measurements

At N32, χ8 and α=.15, two steps with W9 consumed 17.70 CPU seconds and 571.9 MiB in folded storage. Moving the cut used 0.648 seconds and 47.7 MiB. Its seam discarded 7.92×10⁻⁶ squared weight in addition to the physical gates. With W3 the folded layout was faster, 0.0795 versus 0.186 CPU seconds. These single-process evolution measurements compare equal gate parameters. A passing global trajectory must be established separately. [All 23 layout measurements](results/layout.csv)

At N32, χ16, α=.05 and W15, 192 updates through time 0.25 used 94.77 CPU seconds and 426.0 MiB with the direct moving-cut block. Streaming used **21.85 CPU seconds and 83.1 MiB** with a terminal signed amplitude distance of 1.94×10⁻¹² from the direct result. At χ12 the corresponding numbers were 41.56 versus 13.06 CPU seconds and 298.1 versus 71.0 MiB. All four measurements exclude reference scoring. These figures measure agreement between implementations of the lift. [Matched window receipts](results/wide.csv)

At N12, χ16, α=.05 and W11, the direct and streamed moving-cut lifts agree on peak error 0.00400103. Their terminal signed amplitudes differ by 1.10×10⁻¹³ through time 8. Doubling the seam work cap lowers the peak to 0.00396580. At eight sites and full regular cap, the direct and streamed paths also give identical errors to the shown precision for both preparations. [Wide-gate accuracy and resource comparisons](results/wide.csv)

At N32, the 7/3 buffer and regular cap 32 gave a signed-root estimate of 0.00416 at time 1, 0.00502 at time 2, 0.00723 at time 4 and 0.01418 at time 8. These use 16,384 samples per law and independent population TT rank 72 at step 0.03125. The rank-96 estimate at time 8 is 0.01417 with a two-standard-error interval [0.01388, 0.01446]. The regular cap-32 trajectory took 412.9 CPU seconds and 70.5 MiB through time 8. Its 55,211 site swaps discarded 0.000216 in summed squared singular values. The physical updates discarded 0.0000650. [Evolution records](results/asymmetric_scaling_cond-n32a0.05uniformb7-3c32h0.25streamwork2.json) · [Rank-72 scores](results/scaling_score_cond-n32a0.05uniformb7-3c32h0.25streamwork2_cond-p32a0.05uniformc72h0.03125.json) · [Rank-96 scores](results/scaling_score_cond-n32a0.05uniformb7-3c32h0.25streamwork2_cond-p32a0.05uniformc96h0.03125.json)

The staged 32-site trajectory reaches **0.009581** peak global signed-root error through time 8 across all 35 endpoints. It retains 7/3 buffers at χ32 through time 2, then uses 8/4 buffers at χ48. The largest difference between the replayed and original signed roots on the common early clocks was 4.83×10⁻¹⁵. With 16,384 samples per law, the peak at time 8 has a two-standard-error interval [0.009362, 0.009795]. The independent linear population TT uses cap 72 and maximum step 0.015625. At step 0.03125 the peak at the common clocks is 0.00953725 at cap 72 and 0.00953752 at cap 96. An independent terminal holdout with a new random seed and 131,072 samples per law gives 0.009612 with a two-standard-error interval [0.009529, 0.009694]. At the same fine step with the population cap raised to 96, the terminal score is 0.009684 [0.009594, 0.009773]. No material probability clipping occurred on the cap-72 fine-reference scoring samples. Both stages together used 623.3 CPU seconds and 650.2 wall seconds in the evolution calls. Peak full-process RSS was 127.5 MiB, including reference-free checkpoint I/O and prefix verification. The 0.001 target is already exceeded at time 0.375. [Staged evolution receipt](results/asymmetric_scaling_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25.json) · [All endpoints, fine reference](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc72h0.015625all.json) · [Rank-96 control](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc96h0.03125.json) · [Terminal holdout](results/staged_terminal_holdout.json) · [Fine-step cap 96](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc96h0.015625all_t8.json)

The unchanged late-stage controls give 0.009895 at time 8.25 and 0.010131 at time 8.50 in a separate 524,288-sample check. Their two-standard-error intervals are [0.009834, 0.009955] and [0.010066, 0.010195]. The 1% crossing is resolved between these adjacent observation clocks against the continued fine reference. All 17 continuation clocks from time 8 through 12 were scored. The time-12 peak is 0.0133024 at population cap 72 and step 0.015625, and 0.0132531 at cap 96 and step 0.03125. The extension used 397.2 CPU seconds and retained the stored virtual charges, physical ordering, center and random stream. The independent population checkpoint replay errors were 2.00×10⁻¹⁴ and 5.58×10⁻¹⁴ for the two caps. [High-statistics crossing check](results/staged_transition_holdout.json) · [T12 signed scores](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25-t12_cond-p32a0.05uniformc72h0.015625-t12.json) · [T12 evolution](results/asymmetric_scaling_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25-t12.json)

### Transfer to 64 sites

Repeating the calibrated 32-site schedule at 64 sites with the same 7/3-to-8/4 buffers and bond 32-to-48 change gave a peak signed-root error of **0.01382** against population cap 72, step 0.03125. The same controls had given 0.00958 on 32 sites. The 64-site lift completed all 34 steps and 4,352 gates through time 8, using 1,046.7 CPU seconds and 134.5 MiB peak process memory. The seam contributed 0.000139 in summed squared discarded weight and the physical gate splits contributed 0.0000303. Off the transition, doubling the chain already required another accuracy improvement to retain 1% over this horizon. [64-site evolution and rank history](results/asymmetric_scaling_cond-n64a0.05uniformstaged7-3c32-8-4c48h0.25.json)

The following signed scores use the same independent population cap 72 and maximum reference step 0.03125 on both sizes.

| Sites | t=.125 | t=1 | t=2 | t=4 | t=8 |
|---:|---:|---:|---:|---:|---:|
| 32 | .000330 | .004161 | .005020 | .005925 | .009537 |
| 64 | .000447 | .005347 | .006487 | .008193 | .013824 |

The observed time-8 error increased by a factor of 1.45 on doubling the size. The higher-count cap-96 check at N64 gives 0.009636 at time 5.25, 0.009980 at 5.50 and 0.010359 at 5.75. The two-standard-error interval straddles 0.01 at 5.50; it lies below at 5.25 and above at 5.75. At time 8 the cap-96 estimate is 0.013853 [0.013761, 0.013944]. The estimated displacement of the cap-72 and cap-96 reference roots at time 8 is 0.001186. [32-site common-clock scores](results/scaling_score_cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p32a0.05uniformc72h0.03125.json) · [64-site every-endpoint scores](results/scaling_score_cond-n64a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p64a0.05uniformc72h0.03125all.json) · [64-site higher-count check](results/scaling_score_cond-n64a0.05uniformstaged7-3c32-8-4c48h0.25_cond-p64a0.05uniformc96h0.03125all_t5.25-5.5-5.75-8.json)

## Reproduce

Use one BLAS thread per process from the repository root. The asymmetric CSVs include every allocation. Their accompanying compressed score files retain every time endpoint.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pkg=transition_tdvp.swssb_conditional
for prep in uniform pairs; do
  for alpha in .05 .15 .8; do python3 -m "$pkg.asymmetric" 12 "$prep" "$alpha"; done
  python3 -m "$pkg.asymmetric" 16 "$prep" .05
done
python3 -m "$pkg.layout_study"
python3 -m "$pkg.wide_study"
python3 -m "$pkg.wide_study" --factored
python3 -m pytest -q transition_tdvp/swssb_conditional/{tensor,lift,stream}_test.py
```

The N32 directional run uses left/right buffers 7/3, regular cap 32, seam work factor two, and the streamed Schmidt projection. Save the signed amplitudes separately from the independent linear population reference. The sampling command compares normalized signed roots at the common physical checkpoints.

```sh
rootdir=/tmp/cond-n32a0.05uniformb7-3c32h0.25streamwork2
popdir=/tmp/cond-p32a0.05uniformc72h0.03125
python3 -m "$pkg.asymmetric_scaling" "$rootdir"
python3 -m "$pkg.scaling_reference" 32 .05 uniform 72 .03125 8 "$rootdir" --samples 16384 --save-populations "$popdir"
python3 -m "$pkg.scaling_fit_score" "$rootdir" "$popdir" --samples 16384
python3 -m "$pkg.wide_study" --cuts --reference "$popdir"
```

The two-stage N32 run replays the early signed trajectory, verifies all common early checkpoints, then round-trips the MPS, virtual charges, center, site order and pseudorandom generator state at time 2. Its regular cap grows from 32 to 48 and its buffers grow from 7/3 to 8/4. It uses factored matrix actions in the late stage, the same maximum step 0.25 throughout, and saves every physical endpoint.

```sh
staged=/tmp/cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25
fine=/tmp/cond-p32a0.05uniformc72h0.015625all
python3 -m "$pkg.asymmetric_scaling" "$staged" --switch 2 --late-left 8 --late-right 4 --late-cap 48 --verify-prefix "$rootdir"
python3 -m "$pkg.scaling_reference" 32 .05 uniform 72 .015625 8 "$staged" --samples 16384 --save-populations "$fine"
python3 -m "$pkg.scaling_fit_score" "$staged" "$fine" --samples 16384
```

Reproduce the terminal holdout with the archived independent seed and continue the actual time-8 root with its late-stage settings.

```sh
python3 - "$staged/t8.npz" "$fine/t8.npz" <<'CHECK'
import sys
from pathlib import Path
from transition_tdvp.swssb_conditional.scaling_fit_score import unpack
from transition_tdvp.swssb_conditional.scaling_reference import estimate
x, ox = unpack(Path(sys.argv[1]))
p, op = unpack(Path(sys.argv[2]))
print(estimate(x, p, 131072, seed=114937, order_x=ox, order_p=op))
CHECK
late=/tmp/cond-n32a0.05uniformstaged7-3c32-8-4c48h0.25-t12
python3 -m "$pkg.asymmetric_scaling" "$late" --resume-root "$staged" --resume-from 8 --horizon 12 --cap 48 --left 8 --right 4 --layout contracted
```

To reproduce the crossing check, repeat the holdout call for times 8.25, 8.5 and 8.75 with the continuation snapshots, their cap-72 population reference at step 0.015625, 262,144 samples per law, and seed 73709.

```sh
latefine=/tmp/cond-p32a0.05uniformc72h0.015625-t12
python3 -m "$pkg.scaling_extend" "$fine" "$latefine" 32 .05 uniform 72 .015625 --start 8 --horizon 12 --grid .25
python3 -m "$pkg.scaling_fit_score" "$late" "$latefine" --samples 16384
```

The transfer to 64 sites repeats the initial state, time grid, two buffer widths, regular and seam work caps, and gate kernels used for the 32-site staged run.

```sh
transfer=/tmp/cond-n64a0.05uniformstaged7-3c32-8-4c48h0.25
pop64=/tmp/cond-p64a0.05uniformc72h0.03125all
python3 -m "$pkg.asymmetric_scaling" "$transfer" --n 64 --switch 2 --late-left 8 --late-right 4 --late-cap 48
python3 -m "$pkg.scaling_reference" 64 .05 uniform 72 .03125 8 "$transfer" --samples 16384 --save-populations "$pop64"
python3 -m "$pkg.scaling_fit_score" "$transfer" "$pop64" --samples 16384
```
