# Replaying the connected lift comparison

Run at the root of the full checkout, with the [parent environment](../README.md). Use double precision, one BLAS thread per process and Python assertions. Audit the distribution without modifying it using

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
work=$(mktemp -d)
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache"
m=transition_tdvp.predictor_drift_lift.trajectory
D=transition_tdvp/predictor_drift_lift/trajectory
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$m.audit" --base
python3 -m "$m.audit"
```

For fresh executions continue in that shell. Keep the checkpoint archive in `"$work/raw"` until all cross-producer runs have finished. Every job is launched in a new process and the campaign resumes at completed job files. Run `base` before `joint` so that all shared inputs exist. Do not replace a rejected first attempt. To regenerate summaries and the plot from already distributed records, invoke `"$m.analysis"` without `--data` in a disposable checkout.

```sh
python3 -Bu -m "$m.campaign" base "$work/raw" --out "$work/data"
python3 -m "$m.audit" --base --data "$work/data"
python3 -Bu -m "$m.campaign" joint "$work/raw" --out "$work/data"
python3 -Bu -m "$m.campaign" controls "$work/raw" --out "$work/data"
python3 -m "$m.analysis" --data "$work/data"
python3 -m "$m.audit" --data "$work/data"
```

## Data and conventions

* [Individual jobs](data/) are named by the case index, producer and probe method. The [launcher](campaign.py) supplies the original spin, bath and probe driver with the numerical factories. It imports the [published per-step observer](../../adaptive_support_bond_lift/trajectory/campaign.py) unchanged. The production interface sees only the input and local operations. A fresh spin preparation is shared once per case per producer. Each bath is reconstructed independently and each lift's own probe retains its causal history. A cold probe or cross-producer probe uses a new solver on identical serialized numerical tensors, with conversion error independently checked.
* The [audit](audit.py) checks identities, exact geometry, charged work, correction eligibility, loss bounds and cap choices. `grade` from the [earlier observer](../../context_corrected_lift/trajectory/audit.py) scores the first bad prefix and all stage peaks. The status is a guarded pass when all raw signed errors plus `2e-6` are below .01. A raw error at least .01 above the uncertainty allowance confirms a loss. The intervening band is inconclusive. Stops retain their failure status. Audit of this completed archive requires a full branch inventory.
* [Branch scores](scores.csv.gz) contain one row per path. `A_peak`, `B_peak` and `P_peak` include the guard. `common_peak` compares spin anchor times, completed bath maps and layer endpoints, and the final probe. Primary scores also include the split prefixes and every completed spin step for a lift. Ranked uses its continuous spin trajectory and all accepted channel subexposures. Its half-mix endpoint uses exposure nine. The original CMI label on a lift uses four sites, with separate attempted and selected supports. The ranked spin has no discrete split-factor loss label. [Coverage](coverage.csv) reports the same low-path comparison cohort across methods using the original lift's fixed four-site labels.
* `actual` is the pre-cut unitary error on exact incoming split roots. `before_cut` uses the numerical input against the same target. `displacement` includes normalization. `pre_incremental` and `incremental` compare to the principal root for the map applied to the incoming numerical density. The incoming Hermiticity defect, off-domain flag and digest are in each raw probe record. [Transfers](transfer.csv) count probe-only passes against intended and numerical-input targets. The ranked probe on an imperfect input can be outside its intended domain. These are diagnostics and cannot replace own-producer outcomes.
* [Totals](totals.csv) count shared spin preparation once, plus independent baths and probes. Summing the standalone score times would double-count shared preparations. `channels` separates the projected solver, site and orbit paths. `spin` counts internal step labels of the ranked integrator. Observer time excludes solver calls. Wall time includes branching and checkpoint I/O but excludes interpreter startup and final JSON serialization.
* [Factors](factors.csv) summarize physical factors by stage and arm. [Spin histories](spin.csv) aggregate each step interval and [paired paths](paired.csv) compare the four lift arms. `sum_L` and `sum_L4` are sums over the mixtures within each step. Full-path sums including square roots are in the branch scores. When charged time is shown against coverage, use it descriptively under the observed shared load. No single-run speed ratio is claimed.

## Secondary warm transfers

The [warm control](warm.py) was added after freeze to diagnose feedback on shared imperfect inputs. The audit for the distributed files checks the 48 rows in [warm.csv](warm.csv) against [raw transfers](warm.jsonl.gz). With an external `--data` directory that auxiliary check is skipped. Use the following only in a disposable checkout after completing the fresh run above. The script matches spin hashes to jobs in the package directory. Set aside the distributed copies first.

```sh
mkdir "$work/distribution"
mv "$D/data" "$D/warm.csv" "$D/warm.jsonl.gz" "$work/distribution/"
cp -R "$work/data" "$D/data"
python3 -Bu -m "$m.warm" --cache "$work/raw"
python3 -m "$m.analysis"
python3 -m "$m.audit"
```

The warm transfers take a spin export at zero bath probability and begin with empty history for each method. The independently reconstructed bath sets the causal history for the probe. Guard the peak over the input and all ensuing accepted checkpoints, including the conversion norm. The spin preparation itself is outside this secondary grade. The paired interaction column is joint plus Adaptive minus predictor minus drift, using each arm's guarded peak. That contrast includes all differences in adaptive support, compression and incoming error.
