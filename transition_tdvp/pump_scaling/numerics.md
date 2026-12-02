# Pump force correction and targeted diagnostics

For the tested pump trajectories from the vacuum, the recommended production
setting is the legacy current-root pair predictor with **zero projected
corrections** (`predictor_kind="legacy"`, `correction.iterations=0`). Use the
separate rank-opening step and evolve the physical-site root itself. The
unused full-source assembly and residual action can then be skipped. This
recommendation is supported by measured global signed-root errors on these
paths; it is not a claim that the full projected Sylvester equation is solved.

The trajectory comparisons below use that legacy predictor unless stated.
[gaussian_lift.md](gaussian_lift.md) derives its noncommuting correction and
records the signed hybrid extension, together with the failed positive-Gaussian
and strictly positive-cross alternatives. The hybrid is an optional,
mathematically corrected predictor for noncommuting Gaussian states; it has
not shown an accuracy advantage on the tested vacuum paths. The
positive-Gaussian and measured-cross variants are failed diagnostic ablations,
not recommended evolution settings.

`numerics.refine` optionally makes a short correction to a force predicted from the current physical root. When correction is enabled, its default search begins with `K r`, where `r=b-Kv0`, and continues with powers of the projected Sylvester operator. This suppresses nearly invisible directions in the first correction relative to a residual-start search. A relative norm ball limits the correction to a fraction of the predictor. Both choices are optional, and the refinement receipts report the residual of the original projected equation. Predictor-only stages that skip source assembly explicitly report that the source was not evaluated. The recommended zero-correction setting is an inexact closure, not a converged projected solve.

The small least-squares problem is scaled before forming squared singular values, and its norm ball is imposed on orthonormal search coordinates. Tests cover global rescaling by 1e±80, a correction amplified by a nearly singular direction, and the zero-correction case. Neither physical time nor an independent reference is an input to the solver.

`force_diagnostics.py` compares several corrections on archived numerical roots at t=.125. For N8 original, the predictor residual is 6.30e-4 and the force differs from the exact-time reference velocity by .00455. Eight ordinary GMRES directions reduce the residual to 1.23e-5 while increasing that velocity difference to .00961. For the onsite-gain control the corresponding velocity differences are .01812 and .02629. The incoming numerical root already differs from the reference, so this is a truncation-error amplification diagnostic, not a test of force correctness at identical states.

Whole trajectories give the necessary complementary evidence. At N8 with onsite gain, fixed cap16/work24 and local tolerance1e-4, predictor-only evolution reaches T8 with signed-error upper bound7.84e-4 in13.97s, while three range-filtered corrections give4.79e-4 in22.00s. At N12, predictor-only gives1.30e-3 and the three-correction version gives7.35e-4. Thus correcting can improve the accumulated trajectory even when an individual corrected velocity moves farther from the physical reference at that numerical state. Local projected residual and global trajectory error should not be identified.

Trust=.15 is inactive on the N8 corrected trajectory. At N12 it activates once on a rejected trial near t=7.9. Its necessity at later times or larger sizes is not established by the small tests. It remains an explicit bounded-correction option.

For a predictor-only stage, assembling `b` and evaluating `K v0` cannot affect the returned force. The adapter can skip both while recording that the source was not evaluated. The paired N8 original/no-support test retains exactly the same accepted clocks and signed-error intervals; its terminal roots differ by9.6e-16. Physical evolution time drops from68.98s to8.014s, because48.33s of source assembly and11.81s of residual actions were unused by the state update. The original all-stage residual journals remain available as evidence of the inexact closure. This optimization does not turn the predictor-only method into a fully solved Sylvester method.

`resume.extend` continues a saved numerical root at its true physical time, with a cold force seed and the preceding step size. The entire original prefix remains in the journal, costs are cumulative, and duplicate restart observations are stored as provenance rather than accepted steps. Historical absent `skip_unused_source` and `real_action` settings mean false. All continuing paths still use X² from their current physical-site root; observer roots never enter a proposal.

The new fixed-accuracy size tests keep the same cap24/work36, local tolerance3e-5 and predictor-only skipped-source policy for onsite gain. N16 reaches T24 with peak signed upper bound5.24e-4 in57.47s; N32 reaches T24 with8.43e-4 in172.24s. Both paths include every accepted transient state, and neither rejects a step. The reference root's smaller sufficient rank is reported separately in the representation study; requiring a larger evolution rank is a numerical/variational overhead, not an instantaneous storage lower bound. Timings were taken on a shared host.

For the original pump, a physical no-support-projection N8/cap32 path reaches T8 below8.27e-4. A support-preserving continuation from the corresponding support-enabled path reaches T24 below8.92e-4. Original N12 with cap24/no-support projection reaches T24 below8.19e-3. These are different specified accuracy targets and should not be combined into one fixed-accuracy scaling curve.

The final N32 production runs reach `T=24` with the legacy predictor and no
projected corrections. The original pump at state cap 44 has maximum signed
upper bound `0.00963484`, meeting the 1% target in about 422 seconds of evolution.
The onsite-gain-1 pump at state cap 24 has maximum upper bound `0.00084308`,
meeting the 0.1% target in about 172 seconds. These maxima include every accepted
endpoint through the early transient and long-time evolution. The two regimes
use different global targets and must remain separate scaling comparisons;
these endpoint measurements do not certify continuous-time error between
accepted states.

A matched work-cap test does not support increasing the force work rank indiscriminately: at N16 with onsite gain and statecap16, raising work24 to48 gives peak upper bound1.66e-3 rather than1.34e-3. It still misses1e-3 and needs seven retries. The successful statecap24/work36 case therefore cannot be explained merely by retaining a larger intermediate force. This comparison favors moderate work allocation and sufficient stored-state capacity.
