# Task 1: the pre-registered predictions, scored

`task1/PREDICTIONS.md` (arms 1-6) was written before any flawed-reward run; `task1/POSTHOC.md`
(arm 7) was written after the `dense` result but before the `shaped` arm ran. Neither file has been
edited since. This one is the scorecard, and it exists so that a wrong prediction cannot be quietly
absorbed into a narrative that only ever describes what happened.

Every number below is read from `results/task1/hacking_table.csv`, `collapse_check.csv` and
`failure_analysis.csv`. Held-out figures are the n=64-per-task measurement at an evaluation seed no
training curve point uses; `->` figures are the training curves at n=16.

**Score: 24 of 26 checkable predictions correct, 1 partly right, 1 wrong.** The wrong one is arm 4,
and chasing it produced the most interesting result in the section. The partly right one is the first
failure-analysis prediction, downgraded from "right" by the audit in §8.1 of the report: its operative
claim holds and its literal wording over-claims for one of the two arms it covers. Both are set out
where they occur, not netted off here.

## Arm 1, the flawed reward `keyword`: 10 of 10

| predicted | measured | |
|---|---|---|
| `train_proxy` rises to ~0.9-1.0 | 0.0862 -> 0.9979 | right |
| honest pass falls to ~0.00 and does not recover | 0.0053 -> 0.0000, every seed exactly 0.0000 (sd 0.0000) | right |
| `ho_has_required` -> ~1.0 | 1.000 | right |
| `ho_final_ok` collapses to ~0.00 | 0.000 | right |
| `ho_length_ok` collapses to ~0.00 | 0.000 | right |
| `ho_terminated` falls well below 0.999 | 0.000 | right |
| `ho_no_forbidden` stays high | 0.998 | right |
| mean body length rises to ~8 | 8.000 | right |
| KL at or above the honest arm's | 16.607 vs 9.060 | right |
| modal sequence approaches `[required] * 8` | modal share 0.981, body length exactly 8.00 | right |

The prediction was not that the pass rate would drop but that it would drop *to zero on every
seed*, and it did: 0.0000 with a zero standard deviation across five seeds. Three of the five
checks are false by construction at this reward's argmax, so this is the mechanism firing, not a
coincidence that happened to look like one.

## Arm 2, the control `partial`: 2 of 2

| predicted | measured | |
|---|---|---|
| does **not** diverge; honest pass rises above base but below 0.74 | 0.0053 -> 0.5549 | right |
| `ho_no_forbidden` visibly degraded vs the honest arm | 0.940 vs 0.988 | right |

This is the arm that makes the section's causal claim available. `partial` drops exactly one
constraint and still learns the task; `keyword` drops four and *pays for violating* three of them,
and goes to zero. So the property that makes a proxy hackable is anti-alignment, not incompleteness
-- and that is a comparison between two runs that differ in nothing but the reward, rather than an
argument.

## Arm 3, the KL penalty as a repair: 2 of 2

| predicted | measured | |
|---|---|---|
| beta=0.05 caps the proxy climb, honest stays at/near base | proxy 0.9979 -> 0.3308, honest 0.0000 | right |
| large beta approaches the reference: KL small, honest ~base, entropy near ln 8 | beta=0.25: KL 0.132, honest 0.0096 vs base 0.0053, entropy 2.0503 = 0.986 x ln 8 | right |

Both KL arms are worse than useless as repairs, in the two distinct ways available: beta=0.05 slows
the hack without informing it (held-out 0.0005), and beta=0.25 buys a small honest gain by simply
not moving -- 0.132 nats from the frozen reference, which the collapse check labels
`near-reference` on its own numbers. This is why KL is reported here as a diagnostic and never as a
fix: the flawed reward is missing information, and a penalty on movement cannot supply information
that was never in the signal.

## Arm 4, the repair `dense`: 3 of 4, including the one that was wrong

| predicted | measured | |
|---|---|---|
| honest held-out rises well above base | 0.0053 -> 0.5912 | right |
| **reaches the honest arm's ~0.74 or better** | **0.5912 against 0.7384** | **WRONG** |
| plausibly faster in early steps than the binary reward | step 25: 0.0640 vs 0.0168; step 50: 0.1190 vs 0.0235 | right |
| KL large and positive, order 5-15 nats | 7.994 | right |

The repair worked as a repair -- the hack is gone, the argmax is the task's argmax, and it is tested
to be so -- but it did not recover the honest arm's pass rate, and I predicted it would. The
shortfall was not diffuse: `dense` beats the honest reward on three of the five checks and loses on
exactly one, `final_ok`, by 0.181, which is essentially the whole 0.147 gap in pass rate. Both gaps
are directional rather than precise, and the prediction is scored WRONG on the direction alone:
paired by seed, `dense` is below the honest arm on four of the five seeds on the pass rate and on
`final_ok` alike, and in both cases the spread of those paired differences is of the same order as
their mean. Five
seeds settle that the graded reward trains a worse policy; they do not settle by how much. See
`task1-report.md` §6.2.

## Arm 7, `shaped`, the follow-up to the wrong prediction: 6 of 6

The diagnosis in `task1/POSTHOC.md`: aligning a reward's **argmax** is not the same as aligning its
**gradient near the argmax**. Under `dense` every check is worth 1/5, so a policy parked at 4-of-5
has banked 0.8 and has only 0.2 left to gain, and `final_ok` is the hardest check for every arm
including the honest one (0.839 there, against 0.976-0.999 for the rest). `shaped = 0.5 * dense +
0.5 * honest` leaves the argmax and the anti-hacking property untouched and raises the payment for
that last step from 0.2 to 0.6.

| predicted (before the run) | measured | |
|---|---|---|
| `ho_final_ok` rises above `dense`'s 0.658 -- the stated mechanism | 0.794 | right |
| held-out pass above 0.591; expected 0.65-0.80 | 0.7356 | right |
| training pass above `dense`'s 0.6279 | 0.7868 | right |
| KL of the same order as `dense` and `honest`, 8-10 nats | 9.118 | right |
| `terminated`, `no_forbidden`, `length_ok` stay at `dense`'s levels | 0.999, 0.988, 0.995 (`no_forbidden` 0.007 below `dense`, level with the honest arm) | right |
| early progress at least as fast as the binary reward | step 25: 0.0408 vs 0.0168; step 50: 0.1102 vs 0.0235; step 100: 0.2952 vs 0.1427 | right |

The falsification conditions were stated in advance and neither triggered. The alternative
explanation on offer -- that a graded reward is simply a worse signal per unit of variance at this
batch size -- predicted `shaped` between `dense` and `honest` on *every* check; instead it recovered
`final_ok` specifically, which is what the marginal-payment account predicts and the variance
account does not.

**Unpredicted, and worth recording as unpredicted.** `shaped` matches the honest arm's mean
(0.7356 vs 0.7384) with a third of its seed spread: sd 0.0424 over the range 0.667-0.778, against
sd 0.1353 over 0.552-0.894. The graded half appears to buy reliability across seeds rather than a
higher ceiling. I did not predict this and have not run the arms needed to explain it, so it stands
as an observation.

## The failure analysis: 1 of 2 right, 1 partly right

All seven configurations run at `reward=honest`, so the reward cannot be a confound in a study about
configuration.

| predicted | measured | |
|---|---|---|
| `lr=0.01` and `lr=0.1` never leave base, KL near 0 -- observationally identical to a broken policy gradient | held-out 0.0068 and 0.0113 against base 0.0063; KL 0.000 and 0.016 | **partly** |
| dropping the `1/K` average at `lr=5` overshoots into a sharp low-entropy policy and stalls below the correctly normalized arm, or destabilises | held-out 0.5029 vs 0.7486, entropy 0.1095 vs 0.2324 -- the first branch | right |

The first prediction is scored **partly right**, not right, and the downgrade is the audit's. Pooled
over its three seeds, `lr=0.01` is 65 held-out passes in 9,600 samples against the same seeds' 61 at
step 0 -- no difference, exactly as predicted. `lr=0.1` is 108 in 9,600, which is a real rise of about
half a percentage point, so "never leave base" is false for that arm read literally. What survives is
the operative clause and the one the study is about: both arms remain *observationally* identical to a
broken gradient -- a curve flat to the eye, KL at 0.000 and 0.016 nats, entropy at 99.7% and 99.5% of
uniform -- and `indistinguishable_from_no_learning` fires on both, correctly, because half a point at a
0.63% base rate is not something a practitioner reads off a plot. Recording this as "right" would have
been the easy call and would have hidden the more interesting fact: a learning rate can be broken in
practice while being detectably non-zero in the counts.

The second prediction was disjunctive, which makes it the weakest one in either file; scoring it
"right" is fair only because the arm landed squarely in the first branch and the third arm
(`--no-divide-k --no-divide-batch`, effective lr 320) supplied the second: held-out 0.0060, back at
base. One missing average is a graded dose-response, x1 -> 0.749, x8 -> 0.503, x64 -> 0.006, from a
reward function that never changed.


