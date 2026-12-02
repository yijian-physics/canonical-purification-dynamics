# Run physical-site S-II-P on an off-critical model

Run these commands at the repository root with NumPy, SciPy, matplotlib and pytest installed. The timings use one BLAS thread per process.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.general_offcritical.run ring --sites 20 --rate .15 --time 8 --seconds 240
python3 -m transition_tdvp.general_offcritical.run spin --sites 12 --rate 1 --time 8 --seconds 240
python3 -m transition_tdvp.general_offcritical.run spin --spin-marginal --sites 16 --time 8 --seconds 400
python3 -m transition_tdvp.general_offcritical.run pump --sites 8 --rate 1 --time 4 --seconds 240 --save-root /tmp/pump8.npz
```

For the pump the default is a radius-six jump fit and up to four global projected corrections. Set `--jump-radius -1` for the previous-force route or specify the buffer around each physical jump. All three model commands use a fixed cap by default. To enable the existing bond-growth controller, set `--max-cap` above `--cap`. The fixed-cap runs below isolate solver costs at the same spatial storage. The S120 option `--spin-marginal` enables the two-site initial force used for the 16-site result. The production command evolves the physical-site root, checks local time error and samples sign probes. Its output includes physical time reached and the count of force stages above the requested solver tolerance. A completed production run needs independent scoring to establish global signed accuracy. State and force-work caps, tolerances, physical opening duration, checkpoints and force guesses affect the path. Use the individual studies to reproduce a benchmark configuration exactly. Retain the journals from completed runs when comparing initial guesses or solver budgets.

For another qubit generator, provide the Liouvillian MPO in the local vectorization order `(00,01,10,11)`. Its site tensors have axes `(left, output, input, right)`. Supply a normalized Hermitian positive root in the same order. The example below starts at full support. The model also accepts a physical opening callback `opening(t, cap, work) -> (root, receipt)` for an initial change of support. The generator supplied by the caller must preserve Hermiticity and trace.

```python
from transition_tdvp.general_offcritical.mpo import MPOModel
from transition_tdvp.general_offcritical.solver import SolverConfig
from transition_tdvp.unified_siip.adaptive import Config, evolve

model = MPOModel(initial_root, generator_cores)
config = Config(
    opening=0,
    cap=8,
    max_cap=8,
    adaptive_bond=False,
    atol=3e-4,
    work_factor=2,
    reuse_endpoint_force=True,
    solver=SolverConfig(iterations=32, rtol=1e-4),
)
for time, root, receipt in evolve(model, 4.0, config):
    if receipt["accepted"]:
        observe(time, root)
```

To use the local initial guess, pass `seed=LocalResponse(terms)` to `MPOModel`. Each term is a tuple of a zero-based site, a window width and a callable implementing that window's contribution to the density derivative. Overlapping terms add linearly. The window may include spectator sites around a jump. Local dense work grows exponentially with window width. See the correlated chain for construction of the terms and matching full Liouvillian MPO. [Implementation and worked example](cluster_study.py)

For product-word jumps a second optional seed is available as `JumpFitSeed(words, channels)` from `word_gram`. Its product-word array has shape (number of words, number of sites, 2, 2). Each channel is (complex amplitudes of the jump in this array, allowed word indices for the fitted operator). Include the square root of the physical rate in the amplitudes.

The following commands reproduce the 256-site comparison and the larger reported runs using a 1% global endpoint target. Each run takes several minutes depending on the host. The force and error histories can differ with truncation choices and BLAS implementations. Running study scripts can replace an existing journal with the same settings.

```sh
python3 -m transition_tdvp.general_offcritical.cluster_study --n 256 --cap 6 --iterations 32 --T 4 --seconds 400
python3 -m transition_tdvp.general_offcritical.cluster_study --n 256 --cap 6 --iterations 32 --T 4 --seconds 400 --local
python3 -m transition_tdvp.general_offcritical.cluster_study --n 512 --cap 6 --iterations 32 --T 4 --seconds 400 --local --rtol .001 --atol 8e-5
python3 -m transition_tdvp.general_offcritical.pump_bench replay64 --n 64 --cap 16 --iterations 4 --rtol .0005 --atol .0002 --signed-radius 6 --words --fast-words --T 8 --seconds 900
python3 -m transition_tdvp.general_offcritical.pump_bench replay32 --n 32 --cap 16 --iterations 4 --rtol .0005 --atol .0002 --signed-radius 6 --words --fast-words --T 8 --seconds 900
python3 -m transition_tdvp.general_offcritical.compare
python3 -m transition_tdvp.general_offcritical.figure
python3 -m pytest -q transition_tdvp/general_offcritical
```

[SWSSB runs](ring.md) · [S120 runs](spin.md) · [Fermion pump runs](pump.md) · [Opening experiments](opening.md)

To verify the archived package bytes before rerunning any study, run `shasum -a 256 -c results/SHA256SUMS` inside `transition_tdvp/general_offcritical`. The archived global comparisons include repeated measurements and the separately scored 16-site S120 replays. [Environment](results/environment.json) · [Full regression log](results/regression.txt)
