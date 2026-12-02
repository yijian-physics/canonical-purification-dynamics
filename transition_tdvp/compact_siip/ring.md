# SWSSB on the odd periodic ring

The physical-site S-II-P trajectory meets the global signed-root target of 0.01 through time 8 at 20 sites across all four tested rates. The largest error is 0.00804 at the reported bulk transition estimate, α ≈ 0.44. The absorbing-phase test reaches 24 sites at error 0.00669, and the active-phase test reaches 23 sites at error 0.00389. These finite-time comparisons start from the uniform odd ensemble and score every accepted endpoint. [Model definition and transition estimate](../README.md#a-swssb-on-the-odd-parity-ring)

| α | Regime | Peak error, N10 | Peak error, N20 | Center-cut floor, N20 | Same-bond TT-SVD, N20 | Projected actions, N20 |
|---:|---|---:|---:|---:|---:|---:|
| .15 | Absorbing | .00144 | .00444 | .00212 | .00412 | 9,243 |
| .30 | Absorbing | .00127 | .00708 | .00335 | .00642 | 8,589 |
| .44 | Near transition | .00134 | .00804 | .00391 | .00753 | 6,889 |
| .80 | Active | .00132 | .00321 | .00147 | .00296 | 4,867 |

Each run uses root/work caps 20/40, BS3(2) local tolerance 0.0008, maximum time step 0.4, a previous-force seed and up to 96 unpreconditioned MINRES directions at relative tolerance 1e−5. The root starts positive on its full invariant support. The independent continuous-time Markov observer groups configurations by translation, expands their probabilities and compares the positive square root with the evolved signed amplitudes. The peak concerns accepted physical times. For the smaller critical rings, reaching stationarity can take much longer than the measured horizon. Both representation diagnostics are evaluated at the worst trajectory time. The discarded spectrum across the center cut supplies a necessary error floor, and charge-preserving TT-SVD constructs one state at the allowed bond.

## Which work can be removed?

A physical word fixes the prefix parity simultaneously in the tangent bra, root multiplier and tangent ket. The compiled action packs the four allowed parity and local-symbol transitions and reuses their indices throughout a force solve. Only entries encoding the current Krylov vector change. At low bond the ordinary frame contraction avoids preparation overhead. The event-generator MPO is rounded once to numerical precision, reducing its maximum bond from 22 to 14. The scaled instantaneous square of the root reaches bond 111–114 at N20 and is rounded to 40 before the generator projection. The force is rounded to 40 after removing its component along the root. The only evolving state is the odd-sector root. [Charge action](ring_action.py) · [Force](ring.py)

On the same N20 root at α=.44 and time .125, a projected action costs **14.38 ms before and 5.65 ms after charge blocking**. Its relative difference from the existing contraction is 9.5e−16. Preparing the action takes 8.91 ms. Reducing the generator bond changes the source projection from 11.45 to 5.39 ms. Repacking singular vectors as charge blocks changes the square-rounding cost from 23.83 to 24.15 ms. The production adapter therefore reuses the existing TT-SVD. The paired measurements use median process CPU times from alternating evaluations on identical tensors. At N14 the action changes from 8.96 to 2.59 ms. [Kernel measurements](results/ring_kernels.json)

In the N14 end-to-end ablation at α=.44 and time 8, the original contraction, charge blocking with the existing TT-SVD, and charge blocking with packed singular vectors all need 5,218 actions. They produce peak signed error .00275942 with identical accepted and rejected counts (54 and 28). Wall times vary substantially with host load. The fixed-target N10/N20 rows above use the packed copy of the identical TT-SVD. [Original](results/ring_n14_a0.44_t8_legacy_c20_i96_r1e-05_a0.0008.json.gz) · [Production](results/ring_n14_a0.44_t8_legacy-round_c20_i96_r1e-05_a0.0008.json.gz) · [Packed copy](results/ring_n14_a0.44_t8_compact_c20_i96_r1e-05_a0.0008.json.gz)

At N20 and α=.44, a second run through the production adapter reaches time 8 with peak .0080373, 6,889 actions and zero missed force tolerances. The state, work, uncompressed square and generator bonds peak at 20, 40, 111 and 14. The full process peaks at 44.8 MiB through evolution and 145.0 MiB after the observer. [N20 production journal](results/ring_n20_a0.44_t8_legacy-round_c20_i96_r1e-05_a0.0008.json.gz)

## Which accuracy controls matter?

At N20 and α=.44, relaxing the relative force tolerance from 1e−5 to .001 and the direction budget from 96 to 36 reduces projected actions from 6,889 to 2,002. The peak error moves from .00804 to **.00828**, within the same .01 budget. At the relaxed setting, cutting the state/work caps from 20/40 to 16/32 gives **.01252** despite convergence of every projected solve. The rank-16 center-cut floor is .00561 and a direct TT-SVD gives .01110. This establishes failure of the tested cap-16 trajectory while leaving room for a better approximation at that rank. In the earlier matched absorbing control at α=.15, relaxed force solves at cap 20 gave .04184. The same Krylov tolerance has different consequences for these physical states. [Capacity test](results/ring_n20_a0.44_t8_compact_c16_i36_r0.001_a0.0008.json.gz) · [Force-budget test](results/ring_n20_a0.44_t8_compact_c20_i36_r0.001_a0.0008.json.gz) · [Earlier absorbing controls](../general_offcritical/ring.md)

At **N23, α=.80**, root/work caps 20/40, relative tolerance .0001 and 64 directions give peak .003887 with 4,469 projected actions and zero missed force tolerances. The center-cut floor is .001619 and a direct TT-SVD attains .003526. The trajectory takes 163 s and the independent observer including representation diagnostics takes 303 s. Process peak RSS rises from 62.4 MiB through evolution to 607 MiB after scoring. The evolution measurement includes Python imports, receipts and the held accepted roots. At N20 the corresponding ranges across the four tight runs are 50–72 MiB for evolution and 137–157 MiB after scoring. The exponential reference cost enters only after the trajectory is complete. [N23 journal](results/ring_n23_a0.8_t8_compact_c20_i64_r0.0001_a0.0008.json.gz)

At **N24, α=.15**, the identical 20/40 caps and tight solver controls used at N20 give peak **.006689**. The peak occurs at time 8. Its center-cut floor is .002733 and the direct TT-SVD reaches .005956. The tangent space peaks at 6,080 coordinates, and the instantaneous square peaks at bond 111. Across 265 fresh solves, 12,017 projected actions are used. Three calls exceed the requested relative tolerance, with a maximum measured residual of 1.24e-05. The trajectory takes 419 s and reaches a process peak of 53.5 MiB. The observer takes a further 462 s, with process peak RSS rising to 1,057 MiB. To limit temporary assembly storage the observer builds its translation-lumped generator in source-orbit batches. Its small-ring regression reproduces the existing sparse generator across batch boundaries. [N24 journal](results/ring_n24_a0.15_t8_compact_c20_i96_r1e-05_a0.0008.json.gz) · [Batched independent observer](ring_reference.py)

## Reproduction

Use one BLAS thread per process. The first command uses the production TT-SVD. The second reproduces the alternative packing used in the fixed-control table.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.compact_siip.ring_study --n 20 --alpha .44
python3 -m transition_tdvp.compact_siip.ring_study --n 20 --alpha .44 --variant compact
python3 -m transition_tdvp.compact_siip.ring_study --n 23 --alpha .80 --iterations 64 --rtol .0001 --variant compact
python3 -m transition_tdvp.compact_siip.ring_study --n 24 --alpha .15 --seconds 500 --variant compact
python3 -m transition_tdvp.compact_siip.ring_kernel_study
python3 -m pytest -q transition_tdvp/compact_siip/ring_test.py
```

The journals retain the physical clock, signed error and bond at every accepted point, plus the projected residual, setup and solve costs, ranks and stopping information for each force. The ring force contracts physical-site tensors throughout. The regression constructs an independent finite-ring tangent matrix and verifies its action at the initial state and after evolving to time .08. [Study driver](ring_study.py) · [Regression](ring_test.py)
