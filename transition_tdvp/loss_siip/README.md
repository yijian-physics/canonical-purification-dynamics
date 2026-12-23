# Projected Sylvester dynamics across CMI losses

[Results and interpretation](REPORT.md) · [Algorithm and pseudocode](algorithm.md) · [Previous local unitary benchmark](../cmi_loss_lift/REPORT.md)

The common driver is [integrate.py](integrate.py). Use the `EXTENDED` configuration in [study.py](study.py) for the final comparisons. The model supplies a physical input, a projected force, addition, scaling, retraction, distance and storage size. Here is a full signed comparison on the small ring, including all intermediate accepted steps.

~~~python
from transition_tdvp.loss_siip.integrate import evolve
from transition_tdvp.loss_siip.ring import Adapter
from transition_tdvp.loss_siip.ring_study import exact_errors
from transition_tdvp.loss_siip.study import EXTENDED

model = Adapter(16, .8, "pair")
states, work = evolve(model, [0., .25, .5, .75, 1.], EXTENDED)
print(work)
print(max(exact_errors(model, states)))
~~~

## Reproduce

Run from the repository root. The recorded single-thread runs used arm64 macOS, Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4. Exact timings and near-null Krylov directions depend on the machine and numerical libraries. To verify the archived checksums, use the last command **before** regenerating files containing timings.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pytest -q transition_tdvp/loss_siip
python3 -m transition_tdvp.loss_siip.study
python3 -m transition_tdvp.loss_siip.extended
python3 -m transition_tdvp.loss_siip.checks
python3 -m transition_tdvp.loss_siip.gaussian_study
python3 -m transition_tdvp.loss_siip.spin_study
python3 -m transition_tdvp.loss_siip.ring_study small
python3 -m transition_tdvp.loss_siip.ring_study pair
python3 -m transition_tdvp.loss_siip.ring_study sampled
python3 -m transition_tdvp.loss_siip.ring_adaptive
python3 -m transition_tdvp.loss_siip.ring_adaptive --extended
python3 -m transition_tdvp.loss_siip.pump_study
python3 -m transition_tdvp.loss_siip.figure
python3 -m transition_tdvp.loss_siip.verify
(cd transition_tdvp/loss_siip && shasum -a 256 -c results/SHA256SUMS)
~~~

## Data guide

| Files in [results](results) | Contents |
|---|---|
| `extended*.csv` and `long*.csv` | Final shared runs and all scored endpoints. The long table also retains two earlier failures. |
| `comparison.csv` and `endpoints.csv` | Initial warm controller, Ralston RK3, fixed RK4 and fixed RK4 with half the step. |
| `ablation.csv` and `dimer_gates.csv` | Rank and force-reuse controls, and the 88 exact biased-dimer gate prefixes. |
| `ring_*.csv` | Exact 16-site comparisons and separate sampled scaling runs. `ring_extended` uses the final controller. `ring_adaptive` uses the initial controller. |
| `spin_*.csv` | S120 Lawson and fixed baseline controls, fitted lifts, late continuation and distant-pair gate diagnostics. |
| `gaussian_lifts.csv` | Determinant gate replays, first-channel information and the exterior-observable bound. |
| `pump_*.csv` | One-site and two-site spatial controls, reference uncertainty and static Schmidt-tail estimates. |
| `comparison.png` | Short comparisons for the final controller and the matched lifts. |

The main tables use `seconds` for evolution, `setup` for initial state construction or opening, and `observer` for the subsequent check. Cached reference or input construction can reduce these costs. `maxres` and `missed` refer to projected MINRES solves, including rejected trials. `maxcut` is the largest normalized retraction displacement. `bond` is the largest stored endpoint rank, with zero for the non-TT Gaussian chart. `maxdim` counts real tangent coordinates. The `thermal` label denotes the original pump at a supplied positive time after vacuum, with zero **onsite** gain and active bond pumping. The `pair` label denotes the respective distant-correlation inputs.
