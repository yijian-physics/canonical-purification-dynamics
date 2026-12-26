# Canonical purification of a noisy critical Ising chain

What becomes of the two Ising copies in the canonical purification when every spin undergoes dephasing? This directory contains a CPU implementation of the improved **S-II-P (SIIP)** solver, derivations, size-resolved measurements and scripts to repeat the calculation from the Hamiltonian.

[Solver derivation](docs/algorithm.md) · [Critical behavior and bounds](docs/physics.md) · [Slopes](reference/slopes.csv) · [Data guide](reference/README.md) · [Validation](docs/validation.md)

![Entropy slopes, doubled-spin exponents and cross-copy four-spin ratios](docs/scaling.svg)

The initial state is the even ground state of the **open** chain $H=-\sum_{i=0}^{N-2}X_iX_{i+1}-\sum_{i=0}^{N-1}Z_i$. Each site experiences one independent channel $\mathcal E_{P,p}(\rho)=(1-p)\rho+pP\rho P$. Complete dephasing is $p=1/2$. All spatial cuts keep both copies of a site together.

## Results to reproduce

The solver approximates $Y=\sqrt{\rho}$ as a real symmetric MPO. Its vectorization is the canonical purification. The entropy slope is $6[S_{\rm half}(N)-S_{\rm half}(N/2)]/\log 2$. The correlation slope uses the central pair at $r=N/8$ on each chain.

| Noise | $p$ | Working cap | Size pair | $c_{\rm eff}$ | Correlation | Power |
|---|---:|---:|---:|---:|---|---:|
| X | 0.25 | 32 | 128 → 256 | 0.5001 | cross-copy spin | 0.2491 |
| Z | 0.10 | 48 | 64 → 128 | 1.0555 | doubled spin | 0.4958 |
| Z | 0.25 | 48 | 128 → 256 | 1.0572 | doubled spin | 0.5023 |
| Z | 0.25 | 56 | 128 → 256 | 1.0636 | doubled spin | 0.4967 |
| Z | 0.40 | 48 | 128 → 256 | 1.3111 | doubled spin | 0.3042 |
| Z | 0.45 | 48 | 128 → 256 | 0.8048 | doubled spin | 0.2576 |
| Z | 0.48 | 48 | 128 → 256 | 0.5306 | doubled spin | 0.2506 |

The X probe is $\operatorname{Tr}(Y X_i Y X_j)$. The Z probe is $G_X=\operatorname{Tr}(Y U Y U)$ with $U=X_iX_j$. The middle panel uses $G_X$. The right panel tests independence of the two copies at four equally spaced sites with spacing $N/8$. The cap-56 ratio decreases from 1.274 to 1.231 to 1.163, with residual deviations from one.

**Interpretation.** The X data at $p=0.25$ support single-Ising behavior. Weak Z data favor two Ising sectors. At $p=0.48$ an independent finite-chain inequality already confines the exact 128 → 256 power to approximately 0.2453–0.2681. The strong-noise limit at fixed $p<1/2$ remains unresolved. Recoverability of a CFT code and local reversibility are different hypotheses. The [physics note](docs/physics.md) separates exact statements, a conditional argument and the numerical conjecture. No global positivity certificate or critical finite-depth circuit construction is assumed.

## Quick start

Use a fresh virtual environment with CPython 3.12. Commands below start in this directory. The core scripts require only the files here. A sparse checkout avoids the other experiments in the repository.

~~~bash
git clone --filter=blob:none --sparse --single-branch --branch ising-cp-reproduction https://github.com/yijian-physics/canonical-purification-dynamics.git
cd canonical-purification-dynamics
git sparse-checkout set ising_cp
cd ising_cp

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/reference.py
python analyze.py --out results
python tests/dense.py
~~~

The reference check validates the 42 terminal roots represented in the tables, 30 matched size pairs, selected four-point and OPE results, and analytic bounds. The analysis regenerates the figure and CSVs from [stored contractions](reference/). The dense test solves three distinct SIIP routes on eight sites and compares the resulting matrices and correlations with independent diagonalization.

## Recompute from the clean Hamiltonian

Each command takes a **new** output directory. A single-size run produces raw measurements. Adjacent sizes are needed to estimate slopes. The driver selects the working caps and schedules of the original runs and fixes the BLAS thread counts to one.

~~~bash
# Short from-scratch calculation at Z dephasing p=0.25
python run.py --sizes 32 --cases mid --out runs/small

# Weak Z and X together, with an actual size doubling
python run.py --sizes 64 128 --cases x weak --out runs/weak

# All 42 terminal roots, with the cap controls and R2 contractions
python run.py --lowmem --out runs/full
python tests/compare.py runs/full

# Contract saved roots again, independently of the stored CSVs
python run.py --measure-only runs/full/roots --out runs/recontract
~~~

The full run can take hours on a CPU. Allow several GB of available RAM and disk for the largest runs. Low-memory mode regenerates blocks of right environments in forward, endpoint and weighted sweeps. It preserves the working cap. Run large calculations serially if memory is limited. For large jobs, separate the cases or sizes into independent directories. Use the same case and size selection for a partial recontraction. The complete production grid is

| Case | Noise | Sizes | Series | Algorithm |
|---|---|---|---|---|
| `x` | X at .25 | 64, 128, 256 | u, a, x | Cap-24 predictor and two-site sweeps, then two cap-32 refinements |
| `weak` | Z at .10 | 64, 128 | l | Forward predictor and four two-site sweeps at cap 48 |
| `mid` | Z at .25 | 32, 64, 128, 256 | k, f | Same cap-48 route and cap-56 refinement for $N\ge64$ |
| `strong` | Z at .48, .45, .40 | 32, 64, 128, 256 | a | Weighted continuation at cap 48 |
| `control` | Z at .48, .45, .40 | 32, 64, 128, 256 | h | Weighted continuation at cap 32 |

Each run writes a configuration and version record, clean DMRG inputs, solver logs, unprojected roots, measured CSVs, and a results directory. Only the final comparison reads the reference CSVs. Check the absolute differences and the diagnostics before interpreting the slopes. Changes in BLAS and nearly degenerate singular subspaces can perturb nonlinear sweeps.

## Further checks

~~~bash
# Rebuild clean inputs, including the D=36 sensitivity control at N=256
python prepare.py --out runs/clean --high-input

# Check the low-memory implementation and a restart after an odd pass
python tests/storage.py
python tests/resume.py

# Fixed crossover variable instead of fixed p
python matched.py --out runs/matched

# Recompute the analytic finite-size bounds in a separate directory
mkdir -p runs/bounds
(cd runs/bounds && OPENBLAS_NUM_THREADS=1 python ../../solver/finite.py)

# Fit the archived fourth and sixth order coefficients near complete Z dephasing
(cd expansion && python scaling.py)
~~~

The [expansion note](expansion/theory.md) includes the derivation, seeded Monte Carlo commands and small-chain checks. Only that optional calculation needs a C++17 compiler. See [advanced runs](docs/validation.md) for checkpoints, sensitivity tests and reproduction limits.

## Context

These scripts extend the projected canonical-root calculations in the repository's [transition TDVP studies](../transition_tdvp/). Related work includes [Approximate Quantum Error Correcting Codes from Conformal Field Theory](https://arxiv.org/abs/2406.09555) and [Lifting the mixed to the pure](https://arxiv.org/abs/2610.41926). The dephasing parameter in the CFT-code paper is twice the probability used here. The package evaluates CP observables directly. It does not simulate a logical decoder.
