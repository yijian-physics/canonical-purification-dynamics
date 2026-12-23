# Finite exposures in the interacting crossing

[Bath channels](baths.csv) · [Isolated updates](isolated.csv) · [From the product state](prepared.csv) · [Traces](logs/) · [Audit](audit.py)

**At seven spins a generic projected solve passes the high-loss interior test including preparation.** The new stopping rule cuts the median time for this single update by a factor of 3.23 on three matched isolated repeats. The full preparation still dominates. Two seven-spin preparations followed by the bridge pass too, but the default solver takes an orbit shortcut there. The largest generic interacting interior update tested here has nine spins and **intermediate** loss. These small-system results establish no asymptotic scaling.

## Separate endpoint correlations from channel loss

![Endpoint CMI, channel loss and optimal supported error](crossing.png)

[Physical observer](observe.py) reconstructs at all twelve published clocks for $N=5,7,9$ and $V=0,.5,1.4$. The archive records 324 stochastic bath maps with 720 proper window measurements. Each clock starts with the physical spin density from the independent exponential action. For $p>1/2$ the lift sequence uses the deterministic conjugation before the complementary mixture. The ranked preparation places that conjugation after the mixture, as in its previous driver. On the same support the two commute. The deterministic step preserves loss diagnostics and the one-gate optimum by local unitary invariance. Both numerical sequences are graded at their own intermediate points. At $t_c$ the finite map is the exact half-mix.

| $N$ at $V=.5$ | Endpoint CMI at .2 | At $\ln 2$ | At 1.2 | Maximum $L_4$ | Maximum $L_6$ | Maximum $L_8$ |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | .362397 | .697569 | .685638 | .033563 | — | — |
| 7 | .266518 | .693298 | .634762 | .281328 | .025127 | — |
| 9 | .198291 | .693152 | .592787 | .305981 | .166109 | .001589 |

The endpoint quantity is physical $I(1:N\mid 2,\ldots,N-1)$ in nats. The loss compares before and after each individual channel, with only its two affected sites in $S$. Each centered window uses the [prescribed placement](../PLAN.md). Individual bath logs also contain maxima, sums and sums of square roots over all independent reconstructions, clipping negative numerical noise at zero. They do not represent sequential bath evolution.

At $N=9,V=.5,t_c$, the second bath gives centered losses .2654, .1448 and .0003 at four, six and eight sites. Corresponding optimal errors are 23.10%, 12.54% and .02%. For the two adjacent checkpoints each successful within .01, the triangle inequality and unitarity require the exact-input error of that unitary to be below .02. Thus this centered six-site choice is excluded. The [placement control](controls.py) enumerates all intervals containing the affected sites at the crossing. Starting the six-site gate at zero instead of one lowers the optimum to .371%. At width four, even the best placement for that channel has error 23.10%. These statements apply to a single unitary between checkpoints, with no extra recovery circuit. They concern the unitary before TT compression. With an allowed compression displacement $d$, the exclusion threshold increases to $.02+d$. Large loss alone gives no such exclusion.

## General projected updates

[Interior replay](isolated.py) uses the original 12 high-loss rows from [the prior grid](../../cmi_loss_complexity/probes.csv). It adds $V=1.3$ and $1.5$ at seven sites and $V=1.4$ at nine sites, all at .85 with no extra bath. Each centered XX exposure has semigroup time $u=1/8$, hence flip probability $(1-e^{-2u})/2$. Each arm receives a fresh copy of the same numerical MPO. The optimizer sees no CMI, target or reference parameter. The physical observer traces the signed Frobenius distance with no alignment and adds $2\times10^{-6}$. The inputs are numerical principal roots checked by dense reconstruction. The guard is empirical, as in the [physical cross-checks](../../dynamical_markov/TRANSITION.md).

* The original ranked solver and the looser four-Newton control passed all 14 high-loss cases on seven sites. All took the general midpoint route. The frozen sweep failed all 14. At $V=1.4$ the incoming four-site CMI is 1.19873 nats, $L_4=.103581$ and $L_6=.012210$. The four-site optimum is 6.2531%, the six-site optimum .9663% and the sweep's six-site pre-compression error 1.1913%. Here improving the fit remains relevant even with fixed support.
* At nine sites the four-site loss fell to .097375. The six-site optimum rose to 3.324% and the eight-site optimum was .363%. The six-site sweep queried eight sites and reached 3.433% guarded error. Ranked reached .8151% in 23.81 s, with 294 matvecs. Loosening the solve reached .8406% in 14.47 s with 168 matvecs. A separate pre-rounding control reached .8149% in 25.23 s. These are individual measurements.
* The largest 1%-relative Schmidt ranks over spatial cuts of input, target, update and supported initial velocity were 36, 37, 40 and 40 for the seven-site example and 53, 55, 91 and 103 at nine. The initial velocity is calculated by the [independent dense Sylvester observer](../../cmi_loss_complexity/interior.py) with an explicit null-space cutoff. On nine sites the numerical output rank was 80 and peak working rank 320. The full-space density defect $\|Y^2-\rho_{\rm out}\|_F/\|\rho_{\rm out}-\rho_{\rm in}\|_F$ was .00857. This complements the projected solver residual. Relative ranks concern separate vectors and do not impose identical rank requirements on the integrated solution.

### A bounded trial for individual exposures

The [new policy](trial.py) tries one projected Newton correction with relative tolerance .00025 and inexact scale .000005. For a completed midpoint attempt it reverts to stock ranked on the same input if the correction norm exceeds .06, compression exceeds .0004, the largest solve residual exceeds .0021, or the correction norm is unavailable. It charges the attempted path and any retry. This empirical rule is for individual updates. It has no global accumulation guarantee. The rule and baseline wrapper were [hashed](trial.sha256) after examining the seven-site development case, before the new paired series. The [controls](controls.py) reuse the identical input and alternate execution order.

All 14 seven-site high-loss updates passed this trial, worst guarded peak .3752%. At $V=1.4,t=.85$ the trial used 17 matvecs versus 57 for stock ranked. Three stock/trial wall-time pairs in seconds were .3130/.0970, .4179/.1231 and .2889/.1025. Median paired ratio was **3.225** with range 2.819–3.394 and median CPU ratio 3.173. The trial used more error budget, .3162% versus .000230%. The full-space relative density defect grew to .01917. Both signed distances passed on each repeat. Simply relaxing tolerances without the earlier stop produced no comparable benefit in the separate `repeat` series.

The [from-zero trial](confirm.py) reproduced the same numerical input as the stock preparation. The trial passed at .31371% guarded peak, costing 9.69 s to prepare and .071 s for the final update. Stock ranked reached .24927% peak in 7.41 s plus .203 s. The sweep reached .131% before the probe and failed at 1.195% after it. The separate whole-run timings do not show an end-to-end speedup.

## Two prepared chains

The [preparation driver](prepare.py) runs each copy independently from the vacuum through 1.2, on clocks .001, .01, .2, $t_c-.01,t_c,t_c+.01$, 1.2. The lift uses the .025 Strang ceiling. Ranked checks every accepted spin state. Bath reconstructions run on copies, with the ranked half-mix parameter 20 rounding exactly to probability .5. Spin, split and bath observations are saved for each copy. The independent identical histories give a direct two-copy signed error from the measured norm and overlap. The grade includes each half, the paired trajectory and each accepted join prefix with two numerical guards. It also charges the two TT reference conversion radii for isolated bridges and the full-path final comparison. For conservative costs even earlier branches pay for both full spin schedules, both selected bath preparations and the central update. Post-failure diagnostics cannot restore a pass.

| Half length | Total | Ranked worst with preparation | Ranked cost at crossing | Lift worst with preparation | First lift miss for critical branch |
|---:|---:|---:|---:|---:|---|
| 5 | 10 | .1653% | 3.31 s | 33.75% | Join |
| 7 | 14 | .358% | 24.25 s | 33.75% | Join |

The join applies the same central XX exposure across the cut. Orthogonal branches on the **exact** input permit an independent MPO target assembled from their principal roots. The [dense ten-site test](probe_test.py) compares it with full diagonalization. At the crossing $L_4=L_6=L_8=.347767$ nats and the corresponding optima all equal 33.7401%. Even at .2, $L_8=.11261$ on both sizes. For both half sizes every orbit shortcut passed against the physical reference on isolated and numerical inputs. For the isolated critical $5+5$ input, disabling the shortcut gave a general projected midpoint pass with .000400% guarded error in .446 s. The orbit update took .024 s. The general solver was not tested on the larger prepared join. The sweep missed every join and already missed the bath on the 1.2 branches.

## Scrambling controls

The [original exterior isometry](../../cmi_loss_complexity/scramble/extend.py) with seed 120215 at depths zero and eight preserves the first six physical sites, the fixed four-site CMI loss within $10^{-9}$ and the input and output spectra. On this eleven-site auxiliary control the input bond rose from 4 to 64 at essentially zero loss. The generic midpoint solve took .086 s and 2.04 s respectively. Both arms passed. Both lift fits queried exactly four sites. These measurements isolate a change in tensor complexity using spectators, excluded from interacting size claims.

The interacting seven-site `strong` control at seed 120197 and depths 0, 1 and 8 preserves $L_4=.06231$ and the four-site optimum 4.4263%. Here the sweep reads six sites and its error changes from 1.041% to 1.419% between the first and last depths. The four-site invariant does not fix the six-site problem.

## Verification and replay

Run from the repository root with Python assertions. The probe archive contains 69 jobs, 102 isolated attempts and 23 prepared branches, plus the bath and placement diagnostics. The [audit](audit.py) checks signed prefixes, budgets, paired inputs, critical geometry, the two-copy score, CMI invariants and the regenerated tables. All experiments use one BLAS thread, 180 solver seconds, 420 observer seconds and a 2 GiB watchdog. RSS is a process high-water mark including observation and preceding jobs. Shared-host timings are descriptive.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
D=transition_tdvp/interacting_scaling/probes
d=transition_tdvp.interacting_scaling.probes
shasum -a 256 -c "$D/trial.sha256"
python3 -m "$d.audit"
python3 -m pytest -q -p no:cacheprovider "$D"
python3 -m "$d.plots"
```

To repeat all numerics, use a disposable checkout and the same environment. The archive is moved intact to scratch. The commands skip completed jobs when resuming. Regenerated timings vary.

```sh
scratch=$(mktemp -d)
mv "$D/logs" "$scratch/first"
python3 -Bu -m "$d.observe"
python3 -Bu -m "$d.isolated" inside- scramble- repeat-
python3 -Bu -m "$d.prepare" own-bridge-5-ranked own-bridge-5-lift own-center-7-ranked own-center-7-lift
python3 -Bu -m "$d.isolated" join-
python3 -Bu -m "$d.prepare" own-bridge-7-ranked own-bridge-7-lift
python3 -Bu -m "$d.controls"
python3 -Bu -m "$d.confirm"
python3 -m "$d.audit" --write
python3 -m "$d.audit"
```
