# Matched performance and validation

Each row compares the same physical horizon and sampling scope. The practical tables use the fastest completed trial meeting the signed-error target in that force-predictor class. Runtime includes rejections. A minimum over tuning cases is an observed cost. Repeated trials report the median and range separately. RSS is the evolution high-water mark when available. Some older processes include post-run scoring or inherit an earlier high-water mark. The RSS provenance appears in each machine-readable comparison.

## SWSSB ring at rate 0.44

### Minimum observed time at N=10, T=8, scored at every accepted step

| Predictor | Target | Score | A sec | A MiB | A bond/work cap | G sec | G MiB | G bond/work cap |
|---|---|---|---|---|---|---|---|---|
| unassisted | 0.01 | path | 27.6 | 66.5 | 24/48 | 13 | 73.1 | 20/40 |
| unassisted | 0.01 | endpoint | 27.6 | 66.5 | 24/48 | 13 | 73.1 | 20/40 |
| unassisted | 0.001 | path | 27.6 | 66.5 | 24/48 | 22.8 | 70.8 | 20/40 |
| unassisted | 0.001 | endpoint | 27.6 | 66.5 | 24/48 | 13 | 73.1 | 20/40 |
| unassisted | 0.0001 | path | 35.5 | 53.3 | 32/32 | 31.8 | 53.2 | 32/32 |
| unassisted | 0.0001 | endpoint | 35.5 | 53.3 | 32/32 | 31.8 | 53.2 | 32/32 |
| unassisted | 1e-05 | path | 47.2 | 71.3 | 32/32 | 37.6 | 70.6 | 32/32 |
| unassisted | 1e-05 | endpoint | 35.5 | 53.3 | 32/32 | 31.8 | 53.2 | 32/32 |

### Best every-step peak within 512 MiB

| Predictor | Wall budget (s) | S-PCG | S-II-P |
|---|---|---|---|
| unassisted | 5 | — | — |
| unassisted | 15 | — | 0.00159 |
| unassisted | 30 | 0.000139 | 0.000139 |
| unassisted | 60 | 2.99e-06 | 2.98e-06 |
| unassisted | 120 | 2.99e-06 | 2.98e-06 |
| unassisted | 300 | 2.99e-06 | 2.98e-06 |

### Largest size supported by two distinct accepted meshes

| Predictor | Target | Sampling | A sites / bond / work cap | G sites / bond / work cap |
|---|---|---|---|---|
| unassisted | 0.01 | accepted steps | 14 / 32 / 48 | 14 / 32 / 48 |
| unassisted | 0.001 | accepted steps | 14 / 32 / 48 | 14 / 32 / 48 |
| unassisted | 0.0001 | accepted steps | 10 / 32 / 32 | 10 / 32 / 32 |
| unassisted | 1e-05 | accepted steps | 6 / 8 / 16 | 6 / 8 / 16 |

### Repeated timings

| Arm | Sites | T | Series | Root/work cap | Reps | Median sec | MAD sec | Min–max sec | Median MiB | Peak |
|---|---|---|---|---|---|---|---|---|---|---|
| S-PCG | 6 | 8 | timing | 8/16 | 3 | 9.13 | 1.31 | 7.82–12.8 | 43.9 | 2.36e-05 |
| S-II-P | 6 | 8 | timing | 8/16 | 3 | 9.83 | 0.775 | 4.52–10.6 | 45.7 | 2.36e-05 |
| S-PCG | 8 | 2 | timing | 4/16 | 3 | 2.42 | 0.202 | 2.22–2.76 | 51.2 | 0.0427 |
| S-II-P | 8 | 2 | timing | 4/16 | 3 | 1.52 | 0.0463 | 1.47–1.59 | 50.5 | 0.0422 |

## Fermion pump

### Minimum observed time at N=4, T=16, scored at every accepted step

| Predictor | Target | Score | A sec | A MiB | A bond/work cap | G sec | G MiB | G bond/work cap |
|---|---|---|---|---|---|---|---|---|
| Gaussian assisted | 0.01 | path | 4.71 | 52.6 | 16/16 | 3.65 | 52.6 | 16/16 |
| Gaussian assisted | 0.01 | endpoint | 4.71 | 52.6 | 16/16 | 3.65 | 52.6 | 16/16 |
| Gaussian assisted | 0.001 | path | 4.71 | 52.6 | 16/16 | 3.65 | 52.6 | 16/16 |
| Gaussian assisted | 0.001 | endpoint | 4.71 | 52.6 | 16/16 | 3.65 | 52.6 | 16/16 |
| Gaussian assisted | 0.0001 | path | 5.33 | 53.1 | 16/16 | 3.74 | 53.3 | 16/16 |
| Gaussian assisted | 0.0001 | endpoint | 4.71 | 52.6 | 16/16 | 3.65 | 52.6 | 16/16 |
| Gaussian assisted | 1e-05 | path | 7.66 | 56.2 | 16/16 | 7.69 | 56.4 | 16/16 |
| Gaussian assisted | 1e-05 | endpoint | 5.33 | 53.1 | 16/16 | 3.74 | 53.3 | 16/16 |
| unassisted | 0.01 | path | 5.16 | 47.9 | 16/16 | 4.97 | 47.2 | 16/16 |
| unassisted | 0.01 | endpoint | 5.16 | 47.9 | 16/16 | 4.97 | 47.2 | 16/16 |
| unassisted | 0.001 | path | 5.16 | 47.9 | 16/16 | 4.97 | 47.2 | 16/16 |
| unassisted | 0.001 | endpoint | 5.16 | 47.9 | 16/16 | 4.97 | 47.2 | 16/16 |
| unassisted | 0.0001 | path | 15.6 | 51.9 | 16/16 | 15.4 | 51.9 | 16/16 |
| unassisted | 0.0001 | endpoint | 5.16 | 47.9 | 16/16 | 4.97 | 47.2 | 16/16 |
| unassisted | 1e-05 | path | — | — | — | — | — | — |
| unassisted | 1e-05 | endpoint | 5.16 | 47.9 | 16/16 | 4.97 | 47.2 | 16/16 |

### Best every-step peak within 512 MiB

| Predictor | Wall budget (s) | S-PCG | S-II-P |
|---|---|---|---|
| Gaussian assisted | 5 | 0.000115 | 2.64e-05 |
| Gaussian assisted | 15 | 1.97e-07 | 1.97e-07 |
| Gaussian assisted | 30 | 1.97e-07 | 1.97e-07 |
| Gaussian assisted | 60 | 1.97e-07 | 1.97e-07 |
| Gaussian assisted | 120 | 1.97e-07 | 1.97e-07 |
| Gaussian assisted | 300 | 1.97e-07 | 1.97e-07 |
| unassisted | 5 | — | 0.000249 |
| unassisted | 15 | 0.000249 | 0.000249 |
| unassisted | 30 | 3.51e-05 | 3.51e-05 |
| unassisted | 60 | 3.51e-05 | 3.51e-05 |
| unassisted | 120 | 3.51e-05 | 3.51e-05 |
| unassisted | 300 | 3.51e-05 | 3.51e-05 |

### Largest size supported by two distinct accepted meshes

| Predictor | Target | Sampling | A sites / bond / work cap | G sites / bond / work cap |
|---|---|---|---|---|
| Gaussian assisted | 0.01 | accepted steps | 6 / 36 / 64 | 6 / 36 / 64 |
| Gaussian assisted | 0.001 | accepted steps | 6 / 36 / 64 | 6 / 36 / 64 |
| Gaussian assisted | 0.0001 | accepted steps | 6 / 36 / 64 | 6 / 36 / 64 |
| Gaussian assisted | 1e-05 | accepted steps | 4 / 16 / 16 | 4 / 16 / 16 |

### Repeated timings

| Arm | Sites | T | Series | Root/work cap | Reps | Median sec | MAD sec | Min–max sec | Median MiB | Peak |
|---|---|---|---|---|---|---|---|---|---|---|
| S-PCG | 4 | 16 | timing_primary | 16/16 | 3 | 18.1 | 1.77 | 12.1–19.9 | 47 | 2.29e-05 |
| S-II-P | 4 | 16 | timing_primary | 16/16 | 3 | 11.6 | 1.85 | 9.75–15.8 | 49.1 | 2.57e-05 |
| S-PCG | 4 | 2 | timing_restricted | 8/16 | 3 | 5.15 | 0.743 | 4.41–7.05 | 49.2 | 0.0218 |
| S-II-P | 4 | 2 | timing_restricted | 8/16 | 3 | 3.93 | 0.153 | 2.26–4.09 | 48.7 | 0.0218 |

## S120 interval

### Minimum observed time at N=4, T=32, scored at every accepted step

| Predictor | Target | Score | A sec | A MiB | A bond/work cap | G sec | G MiB | G bond/work cap |
|---|---|---|---|---|---|---|---|---|
| unassisted | 0.01 | path | 16.7 | 66.9 | 16/16 | 1.26 | 58.3 | 4/8 |
| unassisted | 0.01 | endpoint | 16.7 | 66.9 | 16/16 | 1.26 | 58.3 | 4/8 |
| unassisted | 0.001 | path | 16.7 | 66.9 | 16/16 | 5.11 | 76.1 | 16/16 |
| unassisted | 0.001 | endpoint | 16.7 | 66.9 | 16/16 | 1.26 | 58.3 | 4/8 |
| unassisted | 0.0001 | path | 24 | 70.9 | 16/16 | 11.1 | 76.1 | 16/16 |
| unassisted | 0.0001 | endpoint | 16.7 | 66.9 | 16/16 | 1.26 | 58.3 | 4/8 |
| unassisted | 1e-05 | path | 24 | 70.9 | 16/16 | 24.4 | 70.4 | 16/16 |
| unassisted | 1e-05 | endpoint | 16.7 | 66.9 | 16/16 | 1.26 | 58.3 | 4/8 |

### Best every-step peak within 512 MiB

| Predictor | Wall budget (s) | S-PCG | S-II-P |
|---|---|---|---|
| unassisted | 5 | — | 0.0081 |
| unassisted | 15 | 0.899 | 4.94e-05 |
| unassisted | 30 | 4.88e-07 | 4.88e-07 |
| unassisted | 60 | 4.88e-07 | 4.88e-07 |
| unassisted | 120 | 4.88e-07 | 4.88e-07 |
| unassisted | 300 | 4.88e-07 | 4.88e-07 |

### Largest size supported by two distinct accepted meshes

| Predictor | Target | Sampling | A sites / bond / work cap | G sites / bond / work cap |
|---|---|---|---|---|
| unassisted | 0.01 | accepted steps | 6 / 16 / 64 | 6 / 16 / 64 |
| unassisted | 0.001 | accepted steps | 6 / 16 / 64 | 6 / 16 / 64 |
| unassisted | 0.0001 | accepted steps | 6 / 16 / 64 | 6 / 16 / 64 |
| unassisted | 1e-05 | accepted steps | 6 / 64 / 64 | 6 / 64 / 64 |

### Repeated timings

| Arm | Sites | T | Series | Root/work cap | Reps | Median sec | MAD sec | Min–max sec | Median MiB | Peak |
|---|---|---|---|---|---|---|---|---|---|---|
| S-II-P | 4 | 0.125 | repeat-isolated | 16/16 | 3 | 3.52 | 0.742 | 2.15–4.26 | 53.8 | 7.28e-07 |
| S-II-P | 4 | 0.125 | repeat-isolated | 8/16 | 3 | 2.62 | 0.326 | 2.3–3.86 | 53.6 | 0.000443 |
| S-II-P | 3 | 0.125 | timing | 4/8 | 3 | 0.451 | 0.00984 | 0.407–0.461 | 52.4 | 0.000125 |
| S-PCG | 4 | 0.125 | repeat-isolated | 16/16 | 3 | 2.59 | 0.322 | 2.02–2.91 | 69.3 | 7.28e-07 |
| S-PCG | 4 | 0.125 | repeat-isolated | 8/16 | 3 | 9.23 | 1.55 | 5.54–10.8 | 46.9 | 0.000443 |
| S-PCG | 3 | 0.125 | timing | 4/8 | 3 | 1.35 | 0.114 | 1.23–1.65 | 52.3 | 0.000125 |

The unassisted force class can still use the physical generator, known invariants, integrators and shared preconditioners. The Gaussian-assisted pump class uses the current root to construct an additional force proposal. Two-mesh entries require two completed trajectories in one configuration family, a mesh-parameter ratio of at least 1.3, different realized accepted time grids, and success at the stated tolerance on both. This checks the sampled target at two resolutions. A continuous-time bound or an asymptotic convergence rate requires more evidence. Censored paths record an additional flag when their prefix already violates the requested tolerance. An empty cell denotes no qualifying completed run.

[Full paths](results/trajectories.csv) · [Paired physical settings and clocks](results/paired_settings.csv) · [Thresholds by predictor](results/matched_accuracy.csv) · [Budget comparisons](results/matched_budget.csv) · [Case classifications](results/classifications.csv) · [Mesh validation](results/mesh_validation.csv) · [Repeated timings](results/repeated_timing.csv)
