# Compatibility of the original backends

[Path-by-path comparison](comparison.csv) · [Baseline sources and hashes](baseline/run.json) · [Adaptive checkout sources and hashes](candidate/run.json)

All 39 passing controls reproduced exactly at all 1,215 scored endpoints, including their integration counters. The two historical failures also reproduced at 144 additional points. The pre-existing backends stayed enabled for this comparison. The direct transfer experiments exercise the new candidate separately.

| Suite | Paths | Scored points | Worst signed error or upper bound |
|---|---:|---:|---:|
| Short | 27 | 468 | .00974478 |
| Through time 8 | 7 | 722 | .00974478 |
| Spatial pump | 5 | 25 | .00940320 |
| Historical failures | 2 | 144 | .06790551 |

The first two suites include a $2\times10^{-6}$ margin in the pass test. Spatial pump uses each independent observer's upper endpoint including its uncertainty. The recorded numbers are fractions. Time measurements are single runs under varying system load. They provide no speed comparison. Peak process RSS including independent observers was 1,044 MiB and 1,165 MiB on arm64 macOS.

## Reproduce

Run in the repository root. The scripts use the independent case inventory and physical clocks of the [earlier harness](../../dynamical_markov/legacy/audit.py). They explicitly set the new base revision, reject archived tables and select separate fresh folders. The baseline checkout must be clean at the recorded revision. The candidate replay ran again after the solver release fix and before commit, so both manifests record the same Git parent. The audit compares exact hashes of all 120 numerical and imported source files. Only the candidate manifest also contains the driver script from the new study. A change to a loaded legacy source invalidates the saved audit.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
old=$(mktemp -d)
out=$(mktemp -d)
git clone --no-hardlinks . "$old"
git -C "$old" switch --detach b0d71d2048ab69ac10ef679a0f288f54547a2491
dir=transition_tdvp/adaptive_spatial_siip/legacy
python3 "$dir/replay.py" baseline --checkout "$old" --out "$out"
python3 "$dir/replay.py" candidate --out "$out"
python3 "$dir/audit.py" --out "$out"
~~~

The stored run used seed 0, Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1. Run `python3 transition_tdvp/adaptive_spatial_siip/legacy/audit.py` to check the stored results. Launch the replay by pathname so the baseline resolves imports from the requested checkout.
