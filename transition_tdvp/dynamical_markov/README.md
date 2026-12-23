# Reproducing the dynamical crossing study

[Main results](REPORT.md) · [Transition checks](TRANSITION.md) · [Unitary lifts](LIFT.md) · [S-II-P and bridge](METHODS.md) · [Spatial MPO crossing](CROSSING.md) · [Original spatial trials](SPATIAL.md) · [Legacy benchmarks](legacy/REPORT.md)

The starting point was [3381727c94cfd3f2a01093a2514509067162e342](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/3381727c94cfd3f2a01093a2514509067162e342), the fetched tip of `research/swssb-conditional-unitary-lift`. The comparison uses a separate checkout of that revision. The only change to the old integration driver is an optional accepted-time callback. The [two new projected frames](../compact_siip/blocks.py) are opt-in. The experimental adapter and all output paths are confined to this directory.

## Environment and checks

Run from the repository root in a fresh checkout. The measurements used macOS on arm64, CPython 3.9.6, binary64 and complex128, with one BLAS thread per process. The new trajectories are deterministic. The legacy replay sets seed 0. Unit tests use seeds 149, 321 and 331. Timings include observed load variation. In particular the nine-site measurements have no repeat interval.

~~~sh
git clone --branch research/dynamical-markov-siip https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics.git
cd canonical-purification-dynamics
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy==2.0.2 scipy==1.13.1 matplotlib==3.9.4 pytest==8.4.2
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
export DYNAMICAL_CACHE="$(mktemp -d)"
d=transition_tdvp.dynamical_markov
dir=transition_tdvp/dynamical_markov
~~~

These checks work with the committed tables, without saved solver states. Use ordinary Python with assertions enabled. The plotters and auditors regenerate summaries and figures.

~~~sh
python3 -m pytest -q transition_tdvp/loss_siip
python3 -m pytest -q "$dir" transition_tdvp/compact_siip
python3 -m "$d.transition_plot"
python3 -m "$d.lift_audit"
python3 -m "$d.spatial_audit"
python3 -m "$d.crossing_audit"
python3 -m "$d.audit"
python3 "$dir/legacy/audit.py"
python3 "$dir/legacy/verify_transfer.py"
python3 -m "$d.figures"
~~~

## Full rerun

Use the same shell and an expendable checkout. The commands below **replace** the study tables and figures. Keep the same scratch directory throughout so each bridge starts from its own solver's numerical trajectory. No saved root is required to start a connected trajectory. Large polar fits, reference diagonalizations and nine-site trajectories can take many minutes.

~~~sh
set -e
python3 -m "$d.transition"
python3 -m "$d.transition_plot"
python3 -m "$d.lift_run" primary --cache "$DYNAMICAL_CACHE/lift_dm"
python3 -m "$d.lift_run" refine --cache "$DYNAMICAL_CACHE/lift_dm_full"
for group in controls halo scale late long_scale nine repeat
do
    python3 -m "$d.lift_run" "$group"
done
python3 -m "$d.lift_prefix"
python3 -m "$d.lift_audit"
python3 -m "$d.lift_plot"
for mode in baseline primary paired ablation scale
do
    python3 -m "$d.study" "$mode"
done
python3 -m "$d.late"
python3 -m "$d.profile"
python3 -m "$d.timing"
python3 -m "$d.bridge"
python3 -m "$d.audit"
python3 -m "$d.figures"
~~~

For the updated large-size solver use the [spatial MPO reproduction steps](CROSSING.md#reproduction). Continue with the [19 time-limited spatial runs](SPATIAL.md#reproduction) and [fresh baseline and candidate replays](legacy/REPORT.md#reproduction-and-data-checks). Those commands include their own audits. Machine load changes which steps fit a time budget. The legacy replay checks a fresh directory for both versions and prevents reads from archived results.

## Configurations and data

The [model](model.py) specifies the physical clocks, the [lift grid](lift_run.py) sets widths, fitting regions, caps and time steps, and the [S-II-P grid](study.py) records openings, controls and refinements. The primary S-II-P policy uses the [EXTENDED](../loss_siip/study.py) controller, midpoint threshold .003 and motion .24, with a .001 opening and a relative denominator floor of `1e-5` in the block solver. Two-copy preparations tighten the controls to .0015 and .18. [Reconstruction](evolution.py) uses finite exposure 9 for a half-mix. [The bridge](bridge.py) specifies the probe times and opening scan.

| Output | How to read it |
|---|---|
| [Reference checks](transition_data/checks.csv) and [states](transition_data/points.csv) | Physical observables, independent discrepancies and rank diagnostics, computed outside solver updates. |
| [Lift summary](lift_data/summary.csv) and [losses](lift_data/losses.csv) | Match endpoint and compressed gate histories by group, size, coupling, settings and trial. A prefix is scored against its own split clock. |
| [Projected summary](siip_data/aggregate.csv) and [cost](siip_data/cost.csv) | Per-run and per-size results. Files ending in `_endpoints.csv` give the histories including exposure times. [Alternating trials](siip_data/alternating.csv) measure passing settings at five and seven sites. |
| [Bridge windows](bridge_data/windows.csv) and [probes](bridge_data/probes.csv) | Size counts spins per half. Isolated inputs are for diagnosis. Prepared probes charge both halves. [Exceptions](bridge_data/failed.csv) preserve the singular control. |
| [Spatial histories](spatial_data/) and [legacy pairs](legacy/comparison.csv) | Every attempted spatial budget has a cost and endpoint file. The legacy comparison separates the historical failures. |

All errors are signed global principal-root distances in Frobenius norm. A primary pass requires a peak below .01 after adding the reference margin. Missing or inapplicable fields are blank. A failed trajectory is never priced as a successful one. B is a collection of independent fixed-time reconstructions from A. Standalone costs price a single requested time from the original product input. Amortized costs count preparation once and accumulate all requested layers.
