# Reproduction guide

## Starting point

The fetched tip of `research/adaptive-bond-finite-size-scaling` and the reviewed version were both `7bd084e651a7d29fbb3e49f13b0c7abe9d920c0d`. The new worktree branched directly from that commit. Before development the parent check verified 506 files, 17,248 event rows, 163 summary rows, 22 tests and five figures. All new files are under `transition_tdvp/residual_adaptive`. No additional spin preparations are required.

Run from the repository root. The archived numerical environment was macOS arm64, Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1. The plots use Matplotlib 3.9.4, ReportLab, pypdf and Poppler's `pdftoppm`. Set `PYTHON` and optionally `PDF_PY` to select separate interpreters. The launcher sets the four BLAS thread variables to one and disables bytecode. Timing and peak RSS are platform dependent. Exact tensor hashes of historical replays can depend on the numerical stack.

```bash
bash transition_tdvp/adaptive_bond_scaling/reproduce.sh check
bash transition_tdvp/residual_adaptive/reproduce.sh check
bash transition_tdvp/residual_adaptive/reproduce.sh plots
```

The check reads committed evidence, recomputes aggregate rows and validates all schedule and trace hashes. Eleven new tests cover physical index order, compression, locality, projected rank, causal composition, rollback, feedback, held-out dynamics and solver separation. Separate checks exercise the old worker, wide fits, transfer and independent observers. The plot command takes an optional second argument for the output directory. It renders nine vector pages and corresponding PNGs without rerunning either solver. The check does not require any untracked spin snapshots.

## Full regeneration

```bash
bash transition_tdvp/residual_adaptive/reproduce.sh fresh
```

The script prints its newly allocated scratch directory. Allow substantial time and free disk for dense reference roots, temporary output states and offline replays. The archived runs used multiple independent workers concurrently. The fresh script defaults to sequential processes so wall-limit stops and timing medians can change. New jobs never overwrite archived evidence. The fresh path creates new machine records, regenerates physical references, runs the earlier controllers, runs the streaming comparisons, executes the full solver matrix, regenerates the circuit probes, writes the aggregate tables, renders the plots and audits the result. A direct full replay in another environment may expose additional time stops. Use the saved-data check to validate the shipped run.

The streaming policy was frozen first, before starting those independent jobs. The main plan then incorporated it and was saved before the two-block evaluation. The 75-sweep strong comparison for the earlier controllers has its own [matched plan](data/strongold/plan.json). Candidate development used the first thirty events of the interacting weak and strong paths. [Pilot logs](data/pilots.csv) retain rounded diagnostics, including a failed sign-unstable projected pilot. These short exploratory logs are not used for scoring. The frozen engine is shared by every final trial.

For selected reruns use the same environment as the launcher. For example, the following runs two trajectories and grades each in a second process. It expects `SCALE_OUT` and `DRIVE_WORK` to refer to the scratch data and work directories after the reference rebuild. Remove already completed entries only in a separate scratch copy or choose an unused output path. The batch runner skips scores already present.

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mod=transition_tdvp.residual_adaptive
python3 -Bm "$mod.run" batch 9duniform-75-lift-full-1 9duniform-75-siip-full-1
python3 -Bm "$mod.tables" partial
```

To retain temporary block states, set `KEEP_BLOCK=1`. Without it, the two strong lift histories needed for independent replay are retained and other checkpoint directories are removed after grading. Circuit probes use `RA_OUT=$SCALE_OUT`. The [earlier-controller commands](OLD.md), [reference commands](OBSERVER.md) and [support experiments](CIRCUIT.md) can also be run separately.

## Reading the archive

Case names begin with spin count. `b` means zero coupling and `d` means 0.5. Suffixes `weak`, `uniform`, `half`, `forty` and `zero` use probabilities $2\times10^{-6}$, $7.5\times10^{-6}$, 0.5, 0.4 and 0 respectively. `merged` and `split` have the same physical endpoints. A two-block job name is case, sweeps, algorithm, policy and repetition, separated by hyphens. `runs` contains the timed trace. `scores` contains grades tied to its SHA-256 hash. The order and number of bath maps come from the parent design. Full policies at nine spins have three fresh trials for both 75-sweep tests and the original weak and strong five-sweep tests. Other two-block trials use one run. Repetition order was alternated at dispatch, with overlapping independent jobs. Use per-run CPU and the observed ranges, especially when processes contended for memory bandwidth.

| Source in the joined tables | Interpretation |
|---|---|
| `archive` | Reviewed first traces with saved per-event grades. The earlier summary also reports selected later attempts. |
| `old` | Fresh earlier policies at 75 weak sweeps plus the longer-budget 11-spin short-policy check. |
| `strongold` | Fresh 75-sweep strong earlier policies. |
| `block` | Two-block evaluation and ablations, including the transfer path. |
| `stream` | Fresh fallback jobs beyond the workspace threshold. |

The event table joins every grade to its original event, physical boundary when present, reference, loss, error interval, bond, work and costs. `actual` is the maximum loss over acted-on windows for the original elementary map. `actual_cumulative` uses the composed prefix for grouped updates. Missing support means no gate acted or that a support measurement was unavailable. The run table additionally records retries, first nonpass, confirmed first miss, accurate prefix and stop reason. `last` is an original event index. `outputs` counts accepted states after conversion. An endpoint-only trial can therefore have `last=324` and `outputs=24`. The timing table pools all attempts with the same source and policy. Consult individual statuses before interpreting the median. Scores after the first miss diagnose drift and cannot restore a pass.

No temporary roots, raw checkpoints, API credentials or environment dumps are part of the evidence.
