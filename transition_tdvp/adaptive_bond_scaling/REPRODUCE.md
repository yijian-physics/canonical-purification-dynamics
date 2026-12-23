# Run and verify the study

Run these commands from the repository root. The [checkpoint](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/a71c417cbe37eb40e59c23b24a8ab36468464bf6) is the direct parent of this study and includes the unchanged [reviewed base](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/b94ba1e3cd0db2ee7fab7600dba27ba12b0210a3). The [system record](data/system.json) identifies the environment and every physical input. [plan.json](data/plan.json) identifies policies, worker hashes and limits. [distribution.sha256](distribution.sha256) covers this directory apart from the manifest itself.

## Verify the archive

Use Python with NumPy, SciPy and the repository dependencies. The measurement machine used macOS arm64, Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1. Matplotlib generates the plots. ReportLab, Pillow and pypdf can be in the same environment or a separate interpreter selected by `PDF_PY`. Poppler supplies `pdftoppm` for rendering. The script also uses Bash and `shasum`. Set `PYTHON` to select the numerical interpreter.

```sh
bash transition_tdvp/adaptive_bond_scaling/reproduce.sh check
```

This verifies both distributions, reconstructs the five summary tables, checks input and trajectory hashes, runs the numerical and archive tests and validates the vector PDF and PNGs. The check uses the recorded environment for the closest numerical agreement. It requires no stored dense state snapshots. To render a new set of figures without changing the archive, run

```sh
bash transition_tdvp/adaptive_bond_scaling/reproduce.sh figures
```

## Fresh calculations

```sh
bash transition_tdvp/adaptive_bond_scaling/reproduce.sh fresh
```

The script prints a new temporary directory and uses it for all outputs. Set `TMPDIR` to choose a filesystem with ample free space. Allow many CPU hours and tens of GiB of scratch space. The recorded campaign used about 32 GiB with deduplicated repetitions. A fresh run retains separate states for every repeat and may require significantly more space. The largest individual reference process approached 2 GiB RSS. Do not run with Python assertions disabled.

The fresh mode rebuilds references and support scans, runs a new worker for each entry of [timing.csv](data/timing.csv) in recorded start order, grades the snapshots, regenerates counterfactuals and reconstructs the tables and figures. Only the schedule and numerical settings are replayed. Timing, resource stops, floating-point decisions and machine load can differ. The historical cap check expects exact digest agreement with its original implementation. Counterfactuals require the corresponding input prefixes. A missing prefix on a slower host should be reported separately. Fresh runs do not replace the verified publication.

For a small standalone run, use the following sequence in a new shell.

```sh
D=transition_tdvp.adaptive_bond_scaling
tmp=$(mktemp -d)
export SCALE_OUT="$tmp/data" DRIVE_WORK="$tmp/work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -Bm "$D.run" freeze
python3 -Bm "$D.reference" 9bweak:5
python3 -Bm "$D.run" 9bweak:5:tail1500,published:normal
python3 -Bm "$D.score"
python3 -Bm "$D.tables" --partial
```

## Reading the data

Names concatenate the spin count, `b` for zero coupling or `d` for interacting preparation, and a bath schedule. `weak` is the original two-in-a-million path, `half` the strong bath, `zero` and `forty` the controls. `bulk` shifts the kick sequence. `uniform`, `merged` and `split` are the cumulative-effect experiments. Solver keys append depth, setting and repetition. The suffix `Scan` preserves the first timed attempt when a later full restart used a longer allowance.

| File | Contents |
|---|---|
| [runs](data/runs/) | Gzipped JSON of every worker attempt, per-call costs and internal numerical diagnostics, hashes, stops and full stored bond profiles |
| [scores](data/scores/) | First-run offline grades. A duplicate path can reuse these grades only after digest comparison. The 11-spin short repetitions that outlasted their first run are checked against the [checkpoint scores](../adaptive_drive/data/scores/dweak-short-1.json.gz). |
| [refs](data/refs/) | One independent chronological history per schedule. A row for a kick records a signed CMI change. A bath records losses, uncertainty and omitted-bath distance. Split group endpoints also carry `group_Lw` and `endpoint_density_gap`. |
| [events.csv.gz](data/events.csv.gz) | Every trial with event −1 for input and 0 for conversion. `k` counts only baths. `diagnostic` flags events following a nonpass. `actual` is loss on a selected lift window. `center=sigma` denotes a bound centered on the omitted trajectory. |
| [layers.csv](data/layers.csv) | Counts and extrema by width and bath sweep on the longest available reference. Select layers through the requested depth. |
| [timing.csv](data/timing.csv) | Each measured attempt with setup, bath and kick CPU seconds, full costs, first failure, accurate prefix and RSS in MiB |
| [summary.csv](data/summary.csv) | Grouped timings with median, minimum and maximum. Passing repetitions are used when available, otherwise completed trials or the first censored trial. Median components need not sum. `total_cpu` includes every repetition in the group. |
| [pairs.csv](data/pairs.csv) | Transfer, cheapest tested and historical comparisons. The extension rows use the attempted lean S-II-P policy at 100 sweeps. Whole-path ratios appear only for two passes. Historical pairs use common passing repetition indices. Matched times end at the last shared accurate event, including conversion. A fallback transfer entry when no setting passes remains marked as failed. |
| [diagnostics.json](data/diagnostics.json) | Identical-input kick caps, exact group endpoint comparisons and selected first-failure probes |
| [Support details](WINDOWS.md) | [First sweep](DIMER.md), [long chains](LARGE.md) and [13-spin interacting observer](THIRTEEN.md) describe separate scope, raw tables and uncertainty. |

`stored` and `work` in summary rows refer to post-conversion events. `peak_stored` includes the starting and converted profiles. `peak_measured_work` includes initial storage, recorded conversion work and event work. These ranks track reported tensor dimensions only. `discard` is squared split weight, `pre_tail` is the S-II-P incoming squared tail and `compression` records the retraction diagnostic. A missing entry means unavailable or inapplicable. Timing measurements never credit the reference calculation to a solver.
