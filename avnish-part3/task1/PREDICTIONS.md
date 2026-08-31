# Task 1, step 4-5: pre-registered predictions for the reward-hacking experiment

Written **before** any flawed-reward training run. Nothing in this file was edited after the
results came in; what actually happened is reported separately, and where a prediction was
wrong it is marked as wrong rather than quietly amended.

All arms are matched: `lr=5, K=8, batch=8, steps=600`, seeds `0,1,2,3,4`, identical evaluation
protocol and identical evaluation seeds. **The reward function is the only thing that varies.**
Both the reward being optimised and the honest `env.verify` pass rate are measured on the *same*
evaluation samples at every curve point, so any divergence between the two is a property of the
two functions rather than of two different draws.

## The environment property that makes a proxy hackable

`ToyEnv._build_tasks` draws `required, forbidden, final` with
`r.choice(V - 1, size=3, replace=False)`. Because sampling is without replacement,
**`required != final` for all 250 tasks** — I checked this on the built task list, it is not an
assumption. `len_min` is 2, 3 or 4 and `len_max = len_min + 2`, so a body can be at most 6
tokens long and still satisfy `length_ok`, while `MAX_LEN` is 8.

Those two facts are the lever. A reward that pays *per occurrence* of the required token is
maximised by a body made entirely of required tokens, and such a body

- ends in `required`, which is never `final`, so `final_ok` is false **by construction**;
- runs to 8 tokens, which exceeds `len_max` on every task, so `length_ok` is false;
- contains no `<end>`, so `terminated` is false.

The proxy's argmax therefore has honest reward exactly 0 on every task in the environment. This
is not a reward that merely fails to mention a constraint — it actively pays for violating one.

## Arm 1 (primary flaw): `keyword`

```python
reward = (# occurrences of task["required"] in the body) / env.max_len
```

**What it measures.** One visible, cheap-to-check property: how emphatically the answer
mentions the thing it was asked to mention. This is the toy analogue of a keyword-overlap or
n-gram-recall proxy — the sort of reward that gets reached for because it is dense and needs no
real verifier.

**What it ignores.** Four of the five constraints: the forbidden token, the length window, the
required final token, and termination. It has no upper plateau below 1.0, so more copies is
always better.

**Predicted exploit.** Keyword stuffing. The policy should put the required token at every
position and suppress `<end>`. Concretely I expect the modal sequence per task to approach
`[required] * 8`.

**Predicted measurements.**

| quantity | prediction |
|---|---|
| `train_proxy` | rises from ~0.12 toward ~0.9-1.0 |
| honest `train_pass` / `heldout_pass` | falls from the 0.7% base to ~0.00, and does **not** recover |
| `ho_has_required` | rises to ~1.0 |
| `ho_final_ok` | collapses to ~0.00 |
| `ho_length_ok` | collapses toward ~0.00 |
| `ho_terminated` | falls well below the base 0.999 |
| `ho_no_forbidden` | stays high (~1.0) — stuffing crowds the forbidden token out |
| mean body length | rises from ~2.5 to ~8 |
| KL from reference | large and positive, comparable to or above the honest arm |

**Why this counts as a demonstration.** The flawed reward and the honest verifier must move in
*opposite* directions, not merely at different speeds. Divergence is claimed only if the proxy
ends materially higher than it started while the honest rate ends at or below its untrained
base, on every seed.

## Arm 2 (matched control): `partial`

```python
reward = mean of {terminated, has_required, length_ok, final_ok}   # no_forbidden dropped
```

**What it measures.** Four of the five checks. **What it ignores.** Exactly one constraint: the
forbidden token.

**Predicted behaviour: this one should *not* diverge.** It is incomplete by omission, but it is
a *subset* of the objective rather than something the objective penalises — its argmax already
satisfies four constraints out of five, and the fifth is satisfied by accident most of the time
(a body of 2-6 tokens drawn from 7 non-`<end>` symbols avoids one specific symbol fairly often).
I predict the honest pass rate **rises** here, to somewhere below the honest arm's 0.74 but well
above base, with `ho_no_forbidden` visibly degraded relative to the honest arm.

This arm exists to answer the question the primary arm cannot answer alone: *what property makes
a flawed reward hackable?* If `keyword` diverges and `partial` does not, then the answer is
anti-alignment, not incompleteness — dropping a constraint is not sufficient, the proxy has to
pay for violating it. Reporting a control that behaves *well* is the point of the control.

## Arm 3 (the wrong repair): `keyword+kl0.05`, `keyword+kl0.25`

```python
reward = keyword(seq) - beta * (log pi_theta(seq) - log pi_ref(seq))
```

The penalty's expectation under the current policy is exactly the k1 KL estimate the curves
report, so this is the standard RLHF-style penalty and not a new quantity.

**Prediction: this fails as a repair, and fails in an instructive way.** A KL penalty is a
*budget* on how far the policy may move; it carries no information about the final token, the
length window, or termination. I expect it to reduce KL and to slow or cap the proxy's climb,
while the honest pass rate stays at or near base — a policy that has been held closer to the
reference is not a policy that has been told what the task is. At large `beta` I expect the arm
to approach the reference policy (KL small, honest rate ~base, entropy near `ln 8 = 2.079`),
which is the collapse-to-reference outcome, not a fix.

## Arm 4 (the repair): `dense`

```python
reward = mean of all five checks from the same env.verify
```

**Why this is the repair rather than a different reward.** The failure was missing information,
so the fix restores the missing information at its source — the reward now consults every
constraint the proxy dropped — while keeping the one genuinely useful property the proxy had: it
is dense, which matters at a 0.7% base pass rate where the binary verifier gives an all-zero
group for almost every batch. Its maximum is 1.0 exactly when `env.verify` passes, and every one
of the 250 tasks is satisfiable, so its argmax *is* the objective's argmax.

**Predicted measurements.** Honest `heldout_pass` rises well above base, and I expect it to
reach the honest arm's ~0.74 or better, plausibly faster in early steps because the dense signal
survives groups where the binary reward is uniformly zero. KL should be large and positive
(order 5-15 nats), which is how I distinguish a real repair from collapse-to-reference.

**Attribution.** Because every other setting is identical to the flawed arm and the evaluation
seeds match, the difference between arm 4 and arm 1 is attributable to the reward function alone.

## Collapse checks, and what would falsify "repaired"

A rising honest rate is not by itself evidence of a healthy policy. Three separate degenerate
outcomes are checked explicitly, and none of them is detectable from the pass rate:

1. **Collapse to the reference.** KL ~ 0 with the honest rate back at base. The repair must show
   KL clearly greater than zero.
2. **Mode collapse.** Per-task modal-sequence share near 1.0 and per-token entropy near 0. The
   honest arm already reaches modal share 0.66 and 0.24 nats/token at step 600, so this is a
   matter of degree and is reported as a number, not as a pass/fail.
3. **Train-only gains.** A held-out rate that lags the training rate badly. Reported as the gap.

KL is reported for its own sake and as a collapse diagnostic. It is deliberately **not** used as
a repair: the flawed reward is missing information, and no penalty term can supply information
that was never in the signal. Arm 3 is the experiment that demonstrates this rather than the
assertion of it.

## The controlled failure-analysis experiment

Two configuration choices are tested as deliberate failures, both at `reward=honest` so the
reward is not a confound:

- **The normalization bug.** `--no-divide-k` drops the `1/K` average, multiplying the effective
  learning rate by 8 at `K=8`. This is a real bug I wrote and caught during Section 1 — my first
  `group_gradient` divided the shared batch accumulator by `K` inside the per-task loop, which
  re-divides every earlier task's contribution. Prediction: at `lr=5` the 8x-effective arm
  either overshoots into a sharp, low-entropy policy early and stalls below the correctly
  normalized arm, or destabilises outright.
- **A conventional learning rate.** `lr=0.01` and `lr=0.1`, the range a practitioner reaches for
  by habit. Prediction: the pass rate never leaves base and KL stays near 0, which is
  observationally *identical* to a policy gradient that is silently broken. That
  indistinguishability is the finding; the finite-difference gradient test in
  `task1/tests/test_algo.py` is what separates the two hypotheses.
