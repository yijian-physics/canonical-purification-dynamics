# Validation and independent reruns

## What was checked for this package

The reference platform used CPython 3.12.16 on Linux with NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib 3.10.8. The tensor calculations use one BLAS thread per process. The solver is deterministic for a fixed implementation of the numerical kernels.

* **Inputs.** Starting from product states, all six clean inputs passed independent energy, norm and parity contractions. Their NPZ hashes matched the original inputs, including the optional $N=256,D=36$ run. Use `python prepare.py --out runs/hash --high-input --strict` for this platform-specific test. Different valid tensor gauges can give distinct hashes.
* **Contractions.** Every one of the 42 terminal roots was remeasured. The tables include fresh vectorized-density-matrix contractions, geometry tests, and X string, spectrum, OPE and four-point diagnostics. Cross-checks against earlier tables include the 12 original $R_1,R_2$ pairs and 42 mixed Z four-point geometries. Only measured numbers are archived here. Use [run.py](../run.py) to generate the tensors.
* **Fresh solves.** A separate calculation started from the Hamiltonian on the size and case subsets below. These commands produce 28 distinct terminal roots. The remaining 14 measurements use previously solved tensors, including strong Z at 128 and 256 sites and the two Z roots at $p=0.25$ on 256 sites. The full grid is scripted. A complete fresh solve of all 42 states was not part of this validation.
* **Independent checks.** The full 180-row finite-chain bound grid was regenerated through $N=1024$. The two optional C++ sampling kernels compiled and passed the small-chain fourth- and sixth-order tests. The power fits use archived production samples. The fixed-$x$ sweep was checked from scratch at $N=32$. The other rows of the [fixed-$x$ table](../reference/matched.csv) are earlier solver measurements.

The commands below start in the package root. Choose new paths. The driver runs the selected calculations serially within each invocation. Running large jobs simultaneously can exhaust memory. One concurrent $N=128$ run stopped before completing a sweep sequence during validation. The blockwise implementation makes it possible to regenerate right environments instead of retaining every suffix.

~~~bash
python run.py --sizes 32 64 --lowmem --out runs/small_grid
python run.py --sizes 128 --cases weak --out runs/weak128
python run.py --sizes 128 --cases mid --lowmem --out runs/mid128
python run.py --sizes 128 256 --cases x --out runs/x_large
python tests/compare.py runs/small_grid
python tests/compare.py runs/weak128
python tests/compare.py runs/mid128
python tests/compare.py runs/x_large
~~~

`run.py` records central absolute differences. The separate comparison checks every row key and all measured values in each applicable production CSV against the reference. It accepts a numerical tolerance via `--atol` (default $10^{-6}$). The 28 fresh terminal results matched all applicable reference tables at the stored CSV precision on the reference platform. The $N=128$, $p=0.25$ Z rerun used the blockwise implementation and completed both caps. The tolerance detects regression on similar platforms. It gives no bound on the distance to the exact state. In particular, parity and swap eigenvectors of nearly degenerate Schmidt levels can rotate between runs.

## Small-system calibration

[tests/dense.py](../tests/dense.py) builds the $256\times256$ Hamiltonian, finds its ground state and applies the channel in the spin basis. It computes a principal square root by independent diagonalization. After putting the SIIP tensors in ket–bra order and projecting onto the reflection-even sector, the observed errors were as follows.

| Eight sites | Working cap | Frobenius root error | Absolute error of $G_X$ |
|---|---:|---:|---:|
| X, .25, two endpoint passes | 24 | 9.96e-5 | 3.31e-7 |
| Z, .25, four endpoint passes | 24 | 2.05e-3 | 5.21e-6 |
| Z, .48, weighted | 32 | 8.64e-7 | 3.33e-11 |
| Z, .45, weighted | 32 | 8.97e-6 | 2.84e-9 |
| Z, .40, weighted | 32 | 7.39e-5 | 1.18e-7 |

Here $G_X$ always uses the pair of doubled spins, including for X noise. The quoted long-distance spin exponent under X noise in the [main table](../README.md) uses a different observable. The dense test also verifies the Z endpoints and direct $R_2$ contraction. Small-system errors cannot be transferred to larger chains.

## Strong Z controls and restart

The standalone solver takes probabilities in $[0.40,0.50)$ and writes a new output directory. Use the following for a small checkpointed run, optional Born-row sampling, a changed seed and product weight, or a larger source bond.

~~~bash
python solver/zsolve.py --n 32 --p .40 --cap 32 --rows 256 --lowmem --checkpoint --out runs/first
python solver/zsolve.py --n 256 --p .48 --cap 48 --seed b --w 1.95 --lowmem --out runs/alternate
python solver/zsolve.py --n 256 --p .48 --cap 48 --input-cap 36 --out runs/input36
~~~

To resume an interrupted first run, use the same settings and the checkpoint from the last completed pass. The destination must be new.

~~~bash
python solver/zsolve.py --n 32 --p .40 --cap 32 --rows 256 --lowmem --checkpoint --resume-from runs/first/sweep_state.npz --out runs/continued
~~~

Pass checkpoints store the current orientation, step number, tensors, symmetry labels and schedule signature. Use the same numerical environment for the regenerated clean input. A completed pass is the smallest restart unit. [tests/resume.py](../tests/resume.py) compared a restart from pass five against continuous evolution. The final Frobenius distance was $8.1\times10^{-16}$. [tests/storage.py](../tests/storage.py) confirmed that the two weighted storage modes agree for $N=32$.

The standalone results include `checks.json`, `measurements.csv` and `sweeps.log`. Inspect the clean-input bias relative to $1-T$, local four-site trace distances, string ratios, physical spin residuals, trajectory sensitivity and displacement after the last pass. A small displacement alone does not establish principal-root convergence. The final spatial projection can double the bond. All statements on critical theories concern finite-size diagnostics. The [theory note](physics.md) specifies which bounds hold for the exact finite chain.
