# Within-budget source projection

[Shared kernel](../compact_siip/stream.py) · [Controlled measurements](stream_bench.py) · [Raw rows](stream_data) · [Stage profiles](stream_profile.md) · [Tests](stream_test.py)

The original guard tests $16 w_{\max}\chi_{\max}^3 \le 6{,}000{,}000$. It can halt on a large bond even if its neighbors are small. Conversely a complete list of open right tiles can be much larger than this estimate. The new full sweep uses the same six-million-element limit for **all explicit source scratch arrays and cached environments combined**, counted as complex128. Separate account is kept of immutable inputs, projected output, Python metadata, library scratch and process high-water memory. This applies to the factorized sweep. Bounded short-chain tiles and the locally closed algebra have separate implementations.

## Algorithm

At an open site let the incoming frame, generator and root dimensions be $f,g,l$, the outgoing generator and root dimensions $h,d$, and $k$ the number of outgoing second-root indices in a slab. The closed environment has shape $(f,g,l,l)$. Multiply it by the sliced right factor and then by the complete left factor of $Y^2$. Apply the generator on the paired input and generator leg. Two reusable complex buffers, each of $4fk\max(gl,gd,hd)$ elements, cover the three products and layout changes. Both arms use the same scratch buffers, with a separate $4fhdk$-element area to retain the first open tile while generating the other. The two tiles contract along identical $(h,d,k)$ legs. Add each contribution before projecting on the left complement. Disjoint slabs exactly partition the original sum and leave physical indices and generator paths intact.

```text
For each adjacent pair, from left to right
    Retrieve the nearest closed suffix to its right.
    Rebuild missing suffixes and cache their closed environments.
    Account for simultaneous input and output environments, packed cores,
    frame copies, block products and shared scratch at this cut.
    Evict low-value checkpoints if needed and choose a fitting slab width.
    If one slab cannot fit, return a workspace stop.
    Sum the pair contractions over slabs and advance the prefix.
    Release the consumed suffix and write the projected coordinate block.
```

A checkpoint's value is the product of adjacent gaps divided by its element count. Eviction aims to keep at least a quarter of the second-root bond in a slab and preserves the nearest required checkpoint and scalar boundary. Recomputing discarded work can cost substantial time. A closed environment still scales cubically at equal root and frame bonds, and three simultaneous environments can themselves prevent a solve.

## Identical-frame controls

These are single-process measurements per contraction, using fresh base-policy states and SHA-256 checks on the associated physical cores, factors and frame. The original projection was invoked directly for offline comparisons, including two frames where the production guard would stop. These measurements give **no additional trajectory passes**. The two guarded frames are the seeded ring after 17 forces and the polarized S120 chain after two. Pump rows use the actual positive-time input after initial retraction. Times are single probes under allocation tracing.

| Case and peak bond | Old estimate, M | New workspace, M | Traced MiB, old → new | Process peak MiB, old → new | Seconds, old → new | Relative source difference |
|---|---:|---:|---:|---:|---:|---:|
| Pump 16, 24 | 1.55 | 2.392 | 104.7 → 37.6 | 176 → 114 | 0.43 → 0.54 | 1.5e-14 |
| Ring 16, 28 | 6.32 | 5.992 | 309.3 → 92.3 | 545 → 295 | 1.16 → 1.28 | 1.4e-15 |
| Pump 32, 32 | 3.67 | 6.000 | 467.9 → 96.4 | 465 → 200 | 3.51 → 3.74 | 3.2e-14 |
| Pump 64, 40 | 7.17 | 5.997 | — → 108.3 | — → 300 | — → 22.52 | 6.7e-14 sampled |
| S120 10, 77 | 21.91 | 5.987 | 684.2 → 93.5 | 709 → 285 | 2.69 → 2.74 | 4.5e-16 |

![Peak source memory by bond](stream.png)

The asterisk marks the omitted full legacy allocation. For the 64-site pump, storing every expanded right tile alone would use 1,679,612,928 bytes. The independent check retained the original contraction order on three blocks, zero-based 2, 31 and 61, comparing 25,344 coordinates. The streamed call computed all 1,108,480 coordinates, using 670 slabs and 99 suffix recomputations. Traced memory includes the complex output underlying the real view. For example its 17,735,680 bytes plus the scheduled 5,997,089 complex128 elements explain the observed 108.3 MiB. Cache and workspace maxima can occur at different sites. Tracing and RSS measure different quantities and can diverge due to allocation and residency.

**Alternatives.** On the 16-site pump's central tile, streaming one incoming generator channel at a time reduced traced allocations from 23.6 to 14.3 MiB and raised time from 10.1 to 18.9 ms. It still needed the full outgoing tile. Virtual slicing bounds both arms. Tightening its limit from six million to 500,000 elements reduced the full projection's traced peak from 37.6 to 8.7 MiB but required 66 extra suffix contractions. Time rose from 0.54 to 0.91 s, with a 2.3e-14 relative difference. Production retains the original element budget.

## Reproduction

From the repository root with single-thread BLAS, first verify the supplied records. Use a new directory for reruns. Each trial writes temporary states only during the process and retains compact measurements.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
d=transition_tdvp.scaling_adaptive_siip
python3 -m "$d.stream_bench"
python3 -m pytest -q transition_tdvp/scaling_adaptive_siip/stream_test.py
out=$(mktemp -d)/measurements
python3 -m "$d.stream_bench" --run --out "$out"
python3 -m "$d.stream_plot" --out "$out"
```
