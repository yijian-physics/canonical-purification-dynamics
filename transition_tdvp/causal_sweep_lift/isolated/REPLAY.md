# Replaying isolated Test A

[Plan](PLAN.md) · [Observations](README.md) · [Context policy](../cold.py) · [Freeze](../cold.sha256)

From the repository root, use double precision, Python assertions and one BLAS thread per worker. The campaign used macOS arm64, Python 3.9.6, NumPy 2.0.2 and SciPy 1.13.1. The testers and figure also use pytest and Matplotlib. The watchdog is 2048 MiB per process. Each solver receives exactly the tensors matching the previous input digest and the same physical operation. No reference data enters a solver.

## Check a distribution

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
out=$(mktemp -d)
export MPLCONFIGDIR="$out/mpl" XDG_CACHE_HOME="$out/cache"
D=transition_tdvp/causal_sweep_lift/isolated
d=transition_tdvp.causal_sweep_lift.isolated
shasum -a 256 -c "$D/../cold.sha256"
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.audit"
```

The audit regrades every exposed checkpoint. It checks the old archive digest, input bytes via their hashes, preparation parameters, reference inputs and windows, time stops, memory, all actual queries, failed proposals, new and inherited bond dimensions, cutoff and polar diagnostics. On fresh context trials it also checks the squared mass relation, width trigger and cost override. The read-only invocation reproduces [summary.json](summary.json) and [scores.csv.gz](scores.csv.gz) from the [fresh calls](calls.jsonl.gz) and the [previous records](../../predictor_drift_lift/isolated/calls.jsonl.gz).

## New measurements

Use a disposable checkout for the following commands, which replace this checkout's report data. Keep the environment block above. Run the frozen context after generating the previous lift baseline. Every stage has two shards operating on disjoint preparations. The original previous and ranked campaigns overlapped, and the context workers started after the previous ones finished while ranked was still running. The serial stage order here is also valid. Timings and time stops can differ.

```sh
for arm in previous ranked sweep
do
  module=campaign
  if [ "$arm" = sweep ]; then module=validate; fi
  for i in 0 1
  do
    python3 -Bu -m "$d.$module" "$out" "$arm" "$i" 2 >"$out/$arm$i.log" 2>&1 &
  done
  wait
done
python3 -m "$d.audit" --pack "$out"
python3 -m "$d.audit"
python3 -m "$d.figure"
```

`campaign` records the previous predictor-and-drift lift (`previous`) and the default production S-II-P exposure (`ranked`). `validate` records the frozen Context implementation (`sweep`). The arm name `sweep` indicates the research branch. These calls have no prior memory. The previous loader's unused experimental `sweep` route predates the separate cold freeze. Use the `validate` driver above for the context study. Each solver is constructed afresh. The worker exits before invoking it if a reconstructed input differs from its fingerprint. A fresh scratch directory is essential because existing case files are treated as completed jobs. Regenerating the input digests requires matching numerical libraries and may depend on the exact process layout.

## Raw fields

Each gzip JSON line contains three independent runs on the same physical case. A run stores the ordered input label and rotation seed, fingerprint, hashes, input and window diagnostics, margin, separate preparation and observation costs, peak RSS, and the solver's own output under `method`. The latter includes every accepted checkpoint in `trace`, charged seconds and the output fingerprint. Lift calls also include all attempted support and context choices in `trials`, fresh queries, rejected times, pre-cut errors on exact and numerical inputs, normalized cut displacement and signed endpoint error. The ranked method records its backend and accepted exposure path.

The CSV adds scores from the three previous archived references for comparison. `peak` includes the guard and `last` is the last observed raw signed error, which can be the incoming error if a solver never progressed. `six_mass_risk` and `six_trigger` are diagnostics from a six-site proposal with six-site context. They are blank if no such trial occurred. `selected_loss` uses the actual active support, while `loss` and `bin` use the fixed four-site partition. Labels `fresh` and `holdout` identify older extension inventories. Every case in this round is a replication.
