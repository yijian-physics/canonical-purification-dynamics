#!/bin/sh
# Full, slow reproduction in two disposable local clones. No tracked output in
# the calling checkout is touched. Launch at the committed study revision.
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
src=$(git rev-parse --show-toplevel)
here=$(mktemp -d)
BASE=$here/review
echo "Fresh replays under $here"
for checkout in "$BASE" "$here/candidate"
do
  git clone --local --no-checkout "$src" "$checkout"
done
git -C "$BASE" switch --detach 33327cc9c4e3f408e7463afcfb8513d8debcef3d
git -C "$here/candidate" switch --detach "$(git -C "$src" rev-parse HEAD)"
cd "$here/candidate"
D="$PWD/transition_tdvp/scaling_adaptive_siip"
d=transition_tdvp.scaling_adaptive_siip
mkdir -p "$here/old" "$here/old/legacy" "$here/cache"
for dir in "$D"/*/
do
  if test "$dir" != "$D/legacy/"
  then
    mv "$dir" "$here/old/"
  fi
done
if test -d "$D/legacy/baseline"
then
  mv "$D/legacy/baseline" "$D/legacy/candidate" "$here/old/legacy/"
fi
# Transfer retries depend on the new timeouts. Both 2400 s crossing probes
# run unconditionally to reproduce the original Newton comparison.
(cd "$BASE" && python3 "$D/base_check.py")
python3 -m "$d.stream_bench" --run
python3 -m "$d.stream_plot"
python3 -m "$d.stream_profile" --run
python3 -m "$d.diagnose"
python3 "$D/trials.py" --baseline "$BASE"
python3 -m "$d.followup" run
python3 "$D/legacy/replay.py" baseline --checkout "$BASE"
python3 "$D/legacy/replay.py" candidate
python3 "$D/legacy/audit.py"
python3 "$D/transfer.py" base --checkout "$BASE"
python3 "$D/transfer.py" candidate
python3 -m "$d.transfer_audit" --primary-only
python3 - "$D/transfer_data/comparison.csv" > "$here/timeouts" <<'PY'
import csv,sys
with open(sys.argv[1]) as f:
    trials={(r["group"],int(r["id"])) for r in csv.DictReader(f)
            if r["status"]=="budget" and (r["reviewed_pass"]=="True" or r["method"]=="base")}
for group,index in sorted(trials):
    print(group,index)
PY
while read -r group index
do
    python3 "$D/transfer_repeat.py" base --checkout "$BASE" --group "$group" --index "$index"
    python3 "$D/transfer_repeat.py" candidate --group "$group" --index "$index"
done < "$here/timeouts"
python3 -m "$d.cross_static"
(
  cd "$BASE"
  python3 -Bu -m transition_tdvp.adaptive_spatial_siip.crossing 9 0.5 \
     --seconds 1200 --mode primary --out "$D/cross_base"
  python3 -Bu "$D/cross.py" baseline stress_17_0.5 stress_33_0.5 stress_65_0.5 \
     primary_5_0 primary_5_0.5 primary_7_0 primary_7_0.5 primary_9_0 \
     large_17_0 large_33_0 large_65_0 long_5_0.5 long_7_0 rotated_7241 \
     refined_5_0 refined_5_0.5 refined_7_0 refined_7_0.5 halfmix pair rotated_197863 \
     --cache "$here/cache"
  python3 -Bu "$D/cross_baseline_retry.py"
)
python3 -Bu "$D/cross_forces.py" candidate --out "$here/stage" --cache "$here/cache"
python3 -Bu "$D/cross_forces.py" candidate primary_9_0.5 --extended --out "$here/stage" --cache "$here/cache"
mv "$here/stage" "$D/cross_candidate"
python3 -m "$d.prefix" overlap
for arm in baseline candidate
do
  for n in 17 33 65
  do
    python3 -m "$d.prefix" "$arm" --n "$n" --cache "$here/cache"
  done
  python3 -m "$d.more_b" "$arm" --cache "$here/cache"
done
for n in 17 33 65
do
  python3 -m "$d.cold_prefix" --n "$n" --cache "$here/cache"
done
python3 -m "$d.audit"
python3 -m "$d.figures"
python3 -m "$d.cross_motion"
echo "Results under $D"
