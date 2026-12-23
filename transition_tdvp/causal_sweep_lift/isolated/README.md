# Isolated Test A

The new context rule recovered **all eight prior nine-site regressions**, bringing the main count from 403 to 411 with no new losses. The lift passed all 68 low-loss probes. All 902 inputs are replications. A cold probe has no transported error, so these observations test context selection alone.

[Plan](PLAN.md) · [Frozen policy](../cold.py) · [First attempts](calls.jsonl.gz) · [Scored checkpoints](scores.csv.gz) · [Summary](summary.json) · [Audit and replay](REPLAY.md)

![Paired signed errors before and after widening the fitting context](context.png)

## Why widening helped

On the 74 nine-site main probes where the previous controller stopped at 6/6, the horizontal coordinate is $\sqrt{2|1-\|T\|_F|}$ for the predicted six-site amplitude $T$. The new rule uses a value above .003 as an additional reason to widen the context to eight sites within the workspace and column limits. The active support stays at six sites. This diagnostic measures a norm defect and carries no rigorous bound on the signed error.

The new controller widened **21** of those probes. All 21 true pre-cut errors fell, with median paired ratio .576 and range .455–.804. Training residuals against the controller's own targets increased on every one, with median ratio 1.705. The other 555 main errors were unchanged. At $V=.5,t=.5,p=0$ widening reduced the guarded error from 1.841% to .915%. The subgroups of 47 context reductions and eight lost passes relative to the older Adaptive lift now pass in full. These previous failures informed development.

## Fresh first attempts

Each row gives the number passing the 1% signed-root criterion at every observed checkpoint. The low subset overlaps the main total. The two interacting extensions are different, previously published inventories.

| Inventory | Cases | Previous joint | New context | Ranked S-II-P | Ranked time stops |
|---|---:|---:|---:|---:|---:|
| Main, five sites | 192 | 142 | 142 | 192 | 0 |
| Main, seven sites | 192 | 153 | 153 | 192 | 0 |
| Main, nine sites | 192 | 108 | 116 | 98 | 90 |
| **Main total** | **576** | **403** | **411** | **482** | **90** |
| Main, low fixed four-site loss | 68 | 68 | 68 | 68 | 0 |
| High-loss interiors | 12 | 0 | 0 | 12 | 0 |
| First interacting extension | 72 | 41 | 42 | 53 | 18 |
| Second interacting extension | 72 | 20 | 20 | 72 | 0 |
| Strong fields | 64 | 64 | 64 | 62 | 2 |
| Transients | 2 | 2 | 2 | 2 | 0 |
| Unpadded joins | 20 | 10 | 10 | 20 | 0 |
| Rotation controls I | 48 | 48 | 48 | 48 | 0 |
| Rotation controls II | 36 | 36 | 36 | 36 | 0 |

The first extension had five more 6/6 to 6/8 changes. All five true pre-cut errors decreased. At $N=9,V=1.9,t=.27,p=.023$ the guarded error fell from 1.164% to .556%, recovering one pass. On the joins the new resource screen changed five final choices from 6/8 to 6/6. These remained infeasible. Of the 165 main misses, 160 had a selected-support optimum outside tolerance and five were feasible fits missed before compression.

No lift timed out or exceeded the memory limit. Ranked completed 486 general midpoint solves on the main grid, with four accuracy misses. Over the complete inventory it finished 772 midpoint solves and 20 orbit exposures on joins. Five midpoint results missed tolerance and 110 calls stopped on time at the input. The archived main ranked result was 515/576, with 54 time stops and seven accuracy misses. On all 792 inputs where both ranked runs reached the endpoint, final errors agree exactly. These timing differences preclude a speed claim.

## Resources and integrity

Under concurrent load the main panel used 180.01, 287.74 and 1148.36 solver seconds for previous joint, new context and ranked respectively. The context-to-previous ratio was 1.60. The first two methods attempted 723 and 744 proposals and charged 37.60 and 61.76 seconds for rejected work. Peak RSS was 563.1 MiB. The largest new-context main workspace estimate was 147,849,216 bytes. New internal bonds reached 128, retained exterior bonds 16, and temporary split dimensions 256. Some inputs had bond 256. Enforcing a whole-state bond limit of 128 on both ends would retain 334 main context passes. All main gate defects were below $10^{-13}$.

Each of the 2,706 calls received the published input digest, the same central probe and the original time and error allowances. The fresh previous lift reproduced all 902 output digests. The archived Adaptive, predictor-and-drift and ranked columns of the score table remain separate from the fresh calls. The new lift changed 31 output digests in total, improved 26 pre-cut errors by more than $10^{-7}$ and worsened none by that amount. The final coverage across all distinct inputs was 633/902, up from 624/902.
