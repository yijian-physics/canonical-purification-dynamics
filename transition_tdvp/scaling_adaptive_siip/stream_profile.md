# Where the live allocations occur

[Profiler](stream_profile.py) · [Stage records and offline scores](stream_profiles) · [Projection controls](stream.md)

Each probe ran in a fresh process with the original policy or the frozen candidate. The tables give MiB of extra live allocations measured by `tracemalloc` above each call's start. The measurement retains child peaks when resetting a nested counter. The maxima can occur on different calls. **Do not add the rows.** They include outgoing arrays and Python instrumentation and exclude untraced allocator or BLAS work. The JSON files give call counts, entry and peak bytes, kernel input and output shapes at peak where applicable, dtypes and process high-water RSS. The physical observer ran only after capturing that RSS and disabling instrumentation. These are single diagnostic probes.

## Seven interacting sites

Continuous A used the original clocks through 0.2. The first channel of B took a fresh copy of that endpoint. The largest guarded errors over these 12 A records and two B records were 0.002454 for the baseline and 0.002455 for the candidate. The two runs each retained 626,080 bytes of A history. No score was fed into the kernels.

| Call | Base MiB | Candidate MiB |
|---|---:|---:|
| A, including opening and history | 22.40 | 6.65 |
| One RK force | 3.87 | 4.13 |
| RK trial with one velocity | 2.39 | 2.39 |
| RK final sum including normalization | 20.08 | 4.23 |
| Single direct addition | 8.03 | 1.53 |
| Root rounding including Pauli conversion | 12.05 | 1.49 |
| Extra staged rounding of increments | — | 0.43 |
| Bounded source | 1.19 | 1.20 |
| Bounded matrix-vector action | 1.34 | 1.40 |
| MINRES including actions | 2.05 | 2.11 |
| Velocity retraction | 1.81 | 1.81 |
| Newton correction force | 3.59 | 3.83 |
| Newton trial mix | 2.49 | 2.49 |
| Whole first B exposure including copy | 4.34 | 4.59 |
| Process RSS before scoring | 129.2 | 82.0 |

The largest direct sum's central complex128 core shrank from $(287,4,287)$ to $(128,4,128)$. The largest allocation in root rounding encountered a raw maximum bond of 287 versus 98. The bounded action allocated three cached $64\times64$ complex128 matrices, totaling 196,608 bytes. At the largest measured Krylov call, both methods took 27 iterations and 28 products with a 13,248-element float64 right-hand side. The first Newton channel needed four baseline corrections and five candidate corrections. Ring and pump workloads have different contraction schedules.

## Sixteen-site pump

The probe stopped deliberately after the **first** force at $t=4$. It scored both the supplied and retracted inputs, with a guarded peak of 0.005654 in each run. No time step was completed.

| Call | Base MiB | Candidate MiB |
|---|---:|---:|
| First force, including post-rounding checks | 113.73 | 96.59 |
| Frame | 1.52 | 1.52 |
| Source | 104.65 | 37.60 |
| Real action | 67.83 | 67.83 |
| MINRES including actions | 71.70 | 71.70 |
| Velocity retraction | 12.45 | 12.45 |
| Process RSS before scoring | 219.3 | 181.5 |

Source savings translated only partly into whole-force savings. The 72,192-element float64 solve took 48 iterations, 49 operator products and one separate post-rounding action. The real insertion train occupied 4,733,312 bytes including $(120,4,120)$ cores, and the fixed operators occupied 3,409,920 bytes including $(48,4,4,48)$ cores. The recomputed full action for the post-rounding check incurs further live memory.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
d=transition_tdvp.scaling_adaptive_siip
python3 -m "$d.stream_profile"
python3 -m "$d.stream_profile" --run --out "$(mktemp -d)/stages"
```
