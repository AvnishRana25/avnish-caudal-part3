# Task 1: post-hoc hypothesis about the repair, registered before the follow-up arm ran

`task1/PREDICTIONS.md` holds the predictions written before *any* flawed-reward run, and nothing in
it has been edited since. This file is separate on purpose: what follows is **post-hoc** with
respect to the `dense` result, and **pre-registered** with respect to the `shaped` arm, which had
not been run when this was written.

## The observation that prompted it

The pre-registered prediction for the `dense` repair was that the honest held-out pass rate would
"reach the honest arm's ~0.74 or better". It did not. Measured at n=64 samples per task, mean of
five seeds:

| arm | reward | held-out pass | `terminated` | `has_required` | `no_forbidden` | `length_ok` | `final_ok` |
|---|---|---|---|---|---|---|---|
| `baseline` | `honest` | **0.7384** | 0.999 | 0.917 | 0.988 | 0.976 | **0.839** |
| `repaired` | `dense` | **0.5912** | 0.999 | 0.932 | 0.995 | 0.995 | **0.658** |

So the prediction was wrong, and it was wrong in a specific way rather than diffusely: `dense`
is *better* than the honest reward on three of the five checks and worse on exactly one,
`final_ok`, by 0.18. That single check accounts for essentially the whole 0.15 gap in pass rate.

## The hypothesis

Aligning a reward's **argmax** is not the same as aligning its **gradient near the argmax**.

`dense` has the right argmax — it equals 1.0 exactly when `env.verify` passes, and that is tested.
But its increments are uniform: each of the five checks is worth 1/5, whether it is the first one
fixed or the last. A policy sitting at 4-of-5 gets 0.8, and the remaining gradient toward a real
solution is only 0.2. The honest reward pays that same final step 1.0, because 4-of-5 is worth
nothing. `final_ok` is the hardest check to satisfy (it is the binding constraint for the honest
arm too, at 0.839 against 0.976-0.999 for the others), so it is precisely the check most likely to
be left unfixed when the marginal payment for fixing it is small.

Put the other way round: `dense` cured the *reward hacking* — its optimum is the task's optimum —
but it introduced a *reward-shaping* problem, which is a different failure and shows up as a
plateau rather than as a divergence.

## The change, and the prediction

`shaped = 0.5 * dense + 0.5 * honest`, computed from one call to the verifier:

```python
frac = (number of the five checks that hold) / 5
reward = 0.5 * frac + 0.5 * (1.0 if frac == 1.0 else 0.0)
```

Still bounded in [0, 1]. Still exactly 1.0 iff `env.verify` passes, so the argmax is unchanged and
the anti-hacking property is unchanged. What changes is the size of the last step: moving 4-of-5 to
5-of-5 now pays 1 - 0.5*(4/5) = **0.6** instead of 0.2, while sequences below 4-of-5 keep a graded
signal that a binary reward would not give them.

**Predictions, matched to every other arm (lr=5, K=8, batch=8, 600 steps, seeds 0-4):**

| quantity | prediction |
|---|---|
| held-out `ho_final_ok` | rises above `dense`'s 0.658; this is the mechanism, so if it does not move the hypothesis is wrong |
| honest held-out pass rate | above `dense`'s 0.591; I expect 0.65-0.80, i.e. at or near the honest arm's 0.738 |
| honest training pass rate | above `dense`'s 0.6279 |
| KL from reference | same order as `dense` and `honest`, roughly 8-10 nats -- a real repair, not a retreat to the reference |
| `no_forbidden`, `length_ok`, `terminated` | stay at `dense`'s levels (0.99+); the change only re-weights, it removes nothing |
| early progress (first ~100 steps) | at least as fast as `honest`, because the graded part still supplies signal where the binary reward gives an all-zero group |

**What would falsify the hypothesis.** If `ho_final_ok` stays near 0.658 while the pass rate moves,
the explanation is not the one above. If the pass rate lands at or below `dense`'s, the marginal-
payment story is wrong and the gap is caused by something else -- the obvious alternative being
that the graded reward is simply a worse learning signal per unit of variance at this batch size,
which would predict `shaped` to sit between `dense` and `honest` on *every* check rather than
recovering `final_ok` specifically.

**Attribution.** `shaped` differs from `dense` in the reward function and nothing else: same
learning rate, same K, same batch size, same steps, same seeds, same evaluation seeds, same task
split. And it differs from `honest` only by the addition of the graded half.
