# Reproducing adaptive spatial S-II-P

[Results](REPORT.md) · [Method and Python example](METHODS.md) · [Validation protocol](POLICY.md)

## Source and environment

The fetched base of `research/dynamical-markov-siip` was [b0d71d2048ab69ac10ef679a0f288f54547a2491](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/b0d71d2048ab69ac10ef679a0f288f54547a2491). The shared numerical changes are four new modules in `compact_siip`. All previously tracked solver files are unchanged. Use the [measured source hashes](solver-v1.sha256) and [release source hashes](solver-release.sha256) together with that base to identify the candidate.

Before held-out tests we froze the policy, numerical kernels and budgets in [the protocol](POLICY.md). A non-default explicit exposure ablation exposed a consumed Python iterator. Its runner materialized the generator once. The release makes that same one-line change in `expose`. [The source check](sources.py) reverses only this list wrapping in memory and verifies the measured hashes. The default benchmark paths never took the affected branch. Both adapters have small direct tests. The cap-24 follow-up and final compatibility replay used the release sources. Additional resource sweeps after examining scaling failures are labeled separately. No policy parameter was changed for primary evaluation.

The run used arm64 macOS 26.5.1, Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and pytest 8.4.2. Real and complex computations use double precision. The physical benchmarks are deterministic. The nonuniform test uses NumPy seed 7241 and the legacy replay uses seed 0. Additional unit test seeds are fixed in the tests. All timings are wall time with one numerical thread per process. Some jobs shared the machine. Use the three alternating within-study repeats for comparative claims. Single resource probes show feasibility and may time out at different steps on other systems.

## Verify the saved results

Run from the repository root. The audit regenerates the derived comparison tables from the new records. The [input guard](verify.py) rejects attempts to open archived data elsewhere in the repository. Assertions must be enabled.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c transition_tdvp/adaptive_spatial_siip/solver-release.sha256
python3 -m pytest -q transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip
python3 -m transition_tdvp.adaptive_spatial_siip.verify
```

There were 146 passing tests. The separate audits recompute coverage, peaks, bounds, checkpoints, backends and decisions from endpoint records. They also check 1,152 cut spectra, 24 crossing runs, 192 probe rows including controls, 18 paired timing rows, six direct and 22 larger transfers, cap sensitivity, and 41 old paths including the two historical failures. Recomputing the physical scores themselves requires rerunning the experiments. Temporary roots are discarded.

## Rerun the measurements

Use a clean copy for fresh output. The following commands and the linked instructions write into the study's data directories. For a new timing run, start with empty output directories so a changed budget cannot leave obsolete resource trials behind. Retain `legacy` source files. The scripts write signed endpoint traces as CSV, compressed CSV or compressed JSON.

1. [Reproduce the fixed-rank and coupled failures](DIAGNOSTICS.md#reproduction-and-table-checks), including the projected residual, cut spectra and diagonal scaling tests.
2. Run the development controls below. `assembly` measures setup reuse independently. `filter_check` forms a dense **projected** matrix only for the small opening comparison.
3. [Run all crossings and bridge probes](CROSSING.md#reproduce), then [the supplementary interacting rank ladder](RANK.md). The default nine-spin interacting case alone took about 17 minutes.
4. [Run direct transfers and scaling](TRANSFER.md#reproduction). Generate primary files before the exploratory controls so that they carry consistent source hashes. The trial count under wall-clock limits can vary.
5. [Replay compatibility on a clean base and the candidate](legacy/README.md#reproduce). Keep the compatibility records separate from the direct transfer measurements.

```sh
d=transition_tdvp.adaptive_spatial_siip
python3 -m "$d.accuracy_trials"
python3 -m "$d.assembly"
python3 -m "$d.filter_check" --run
python3 -m "$d.accuracy_audit" --plot
```

The [primary solver](../compact_siip/adaptive.py), [bounded contractions](../compact_siip/tiles.py), [defect probes](../compact_siip/defect.py) and [jump projection](../compact_siip/orbit.py) can be used without the comparison harness.
