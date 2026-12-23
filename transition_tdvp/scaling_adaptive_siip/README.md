# Running the spatial scaling study

[Results](REPORT.md) · [Policy and budgets](PLAN.md) · [Numerics](algorithm.md) · [Environment](environment.json) · [Frozen source IDs](frozen.sha256)

The base is [33327cc9c4e3f408e7463afcfb8513d8debcef3d](https://github.com/xiaoyanghuangphys-create/canonical-purification-dynamics/commit/33327cc9c4e3f408e7463afcfb8513d8debcef3d). Fetching `research/adaptive-spatial-siip` returned that exact reviewed revision. The independent working copy of the baseline remained clean. The new policy is implemented by three added modules in `compact_siip`. Tracked baseline solver files are unchanged.

## Check the stored outputs

Run from the root of a full Git checkout containing the base commit. Numerical packages and versions are in [the environment record](environment.json). Computations used an Apple M2 host and double precision. All timing pairs start fresh processes. Other jobs shared the host, so use paired ranges to evaluate variability.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
D=transition_tdvp/scaling_adaptive_siip
d=transition_tdvp.scaling_adaptive_siip
shasum -a 256 -c "$D/frozen.sha256"
python3 -m pytest -q transition_tdvp/loss_siip transition_tdvp/compact_siip transition_tdvp/dynamical_markov transition_tdvp/adaptive_spatial_siip transition_tdvp/scaling_adaptive_siip
python3 -m "$d.audit"
python3 -m "$d.figures"
python3 -m "$d.cross_motion"
python3 -m "$d.stream_plot"
```

[The combined audit](audit.py) blocks reads of other studies' result files with one explicit exception for the requested input case definitions. It verifies the measured sources, reconstructs physical transfer input hashes and initial errors, checks every endpoint decision, checks both margins on joins, enforces backend and clock inventories, checks common retry prefixes, and rederives the summary tables. It also verifies every old backend's numerical fields and counters. Observer measurements on discarded intermediate states can be regenerated only by a fresh numerical replay.

To verify the earlier archive, use an untouched checkout at the base. The driver compares the regenerated summary tables in memory to keep that checkout clean.

```sh
script="$PWD/transition_tdvp/scaling_adaptive_siip/base_check.py"
BASE=$(mktemp -d)/review
git clone --local --no-checkout . "$BASE"
git -C "$BASE" switch --detach 33327cc9c4e3f408e7463afcfb8513d8debcef3d
(cd "$BASE" && python3 "$script")
```

## Rerun the experiments

[The full command sequence](replay.sh) creates separate local clones of both committed revisions and fresh output folders. It prints the destination. Allow time for the two nine-spin comparisons and the two compatibility sweeps. Use the same numerical environment. The supplied records came from the individual commands in this sequence. Some of the original runs were concurrent. Wall stops and memory residency depend on the machine. The audit specifically tests reproduction of the recorded conclusions and flags deviations.

```sh
sh transition_tdvp/scaling_adaptive_siip/replay.sh
```

For individual measurements see the [transfer matrix](transfers.md), [crossing and bridge protocols](crossing.md), [additional prefix observer](reference.md), [memory measurements](stream.md) and [allocation profiles](stream_profile.md). The following commands rerun the paired timings, matched-cap controls, rejected strategies and compatibility suite. Use a fresh copy with `trials_data`, `followup_data`, `diagnosis` and the two `legacy` data subfolders moved aside. Keep the `legacy` Python drivers. Supply the absolute path to the clean `BASE` checkout created above.

```sh
python3 "$D/trials.py" --baseline "$BASE"
python3 -m "$d.trial_audit"
python3 -m "$d.followup" run
python3 -m "$d.diagnose"
python3 "$D/legacy/replay.py" baseline --checkout "$BASE"
python3 "$D/legacy/replay.py" candidate
python3 "$D/legacy/audit.py"
```

## Solver interface

```python
from transition_tdvp.compact_siip.scaling import Policy, evolve, expose
from transition_tdvp.dynamical_markov.model import TIMES, X, generator, terms

h, jumps = terms(7, .5)
path, info = evolve(None, [0., *TIMES], generator(7, h, jumps),
                    strings=(h, jumps), policy=Policy(), seconds=360)
assert info["status"] == "complete"
layer, costs = expose(path[-1][1], {0: X, 2: X}, .125)
assert costs["status"] == "complete"
```

For general inputs, pass the physical root cores and increasing times beginning at the supplied time. A completed solve needs independent scoring to establish accuracy. An interrupted solve returns its accepted prefix. `details` is diagnostic data on internal coupled solves. Only `path` consists of submitted physical endpoints.
