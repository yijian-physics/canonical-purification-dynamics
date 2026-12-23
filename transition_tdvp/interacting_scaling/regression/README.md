# Six-site physical transfer checks

[Summary](summary.csv) · [First attempts](logs/) · [Original benchmark](../../adaptive_local_lift/transfers/README.md) · [Audit](audit.py)

Both ranked policies passed all six direct transfers. The published adaptive transfer lift reproduced all six recorded misses. The new short-memory lift passed two. The pump vacuum error increased for both new policies. The table gives peak global signed-root error in percent with the $2\times10^{-6}$ guard, including every accepted state or physical channel and all mandatory clocks.

| Family | Supplied input | Time range | Ranked | Tuned ranked | Adaptive lift | New lift |
|---|---|---|---:|---:|---:|---:|
| SWSSB | Seeded | 0–1 | .0425 | .0425 | 46.614 | **.1101** |
| SWSSB | Pair | 0–1 | .1426 | .1694 | 25.504 | 20.258 |
| S120 | Biased | 0–1 | .0096 | .0247 | 5.760 | **.0223** |
| S120 | Pair | 0–1 | .0059 | .0059 | 45.938 | 45.938 |
| Pump | Vacuum opening | .001–.5 | .1033 | .3826 | 19.130 | 44.714 |
| Pump | Thermal | 1–1.5 | .0387 | .1559 | 11.084 | 9.307 |

All arms start with the same six-site paired MPO and generator fingerprint from the [direct constructors](../../adaptive_spatial_siip/transfer.py). The [ranked runs](replay.py) evolve the physical spatial MPO with the published and [tuned](../ranked/tune.py) integrator settings. The single-channel center solver is not invoked on these continuous transfers. Gaussian and classical reductions are confined to input preparation and observation. The transfer harness forbids Gaussian or dense reference calls during evolution. Published ranked and adaptive rows agree with the earlier peak errors to within $10^{-7}$ in norm.

The [local adapter](lift.py) converts the supplied input into real Hermitian coordinates and uses the frozen [new policy](../policy.py). It retains the original channel order. Each SWSSB seam operation is routed with paired adjacent swaps, including 192 swaps per run. No parity record enters the SWSSB simulation. S120 dephasing and SWSSB reset use Kraus operators recovered from the physical channels. Each pump fit receives the exact five-site marginal channel with the Jordan–Wigner string retained inside the window. The omitted unitary prefix outside the window cancels in the marginal trace. [Tests](regression_test.py) verify this identity on a random six-site density, including off-diagonal matrix elements. The [independent prefix observer](../../adaptive_local_lift/transfers/observer.py) uses the complete physical Fock creation strings at this size. No Gaussian ansatz enters the numerical lift.

The new lift retained a coefficient count of at least $4^6$ in 47 of 56 biased S120 updates, all 36 updates on either pump and zero of 44 seeded SWSSB updates. The five-site support does not establish bounded information use. Its treatment of pump channels can lose correlations involving the exterior even with exact local marginals. The full logs retain diagnostic continuations after a miss. The audit includes the first miss and every later error. A later recovery never restores a pass. Solver time in `summary.csv` includes input conversion, generator preparation and evolution. Wall time and CPU time include observation. Each attempt uses its own process. No speed comparison is inferred from these single measurements.

## Replay

Run at repository root with the [study environment](../environment.json). The first commands check archived results.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
D=transition_tdvp/interacting_scaling/regression
d=transition_tdvp.interacting_scaling.regression
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider "$D"
```

For fresh runs in a disposable checkout, use the same environment. Numerical input digests are specific to the recorded software and hardware.

```sh
scratch=$(mktemp -d)
mv "$D/logs" "$scratch/original"
python3 -Bu -m "$d.replay"
python3 -Bu -m "$d.lift"
python3 -m "$d.audit" --write
python3 -m "$d.audit"
```
