# Task 1 — Policy gradient on `toy_env`, reward hacking, repair, and failure analysis

Every number below is a value read out of a CSV or JSON file under `results/task1/`. The file and
column are named next to each claim. Nothing here is estimated, remembered, or rounded twice.

**Rounding convention.** Pass rates and per-constraint rates are counts over a fixed number of
samples, so they are exact decimals; where a table shows one it is either the exact value or a
half-up rounding of it to the digits displayed. KL, entropy and standard deviations are irrational
in general and are half-up rounded to the digits shown. Differences are computed from the raw values
and then rounded, never from the rounded values, so a difference column may not equal the visible
subtraction in its last digit. Every raw file carries full precision.

## 1. Headline

| arm | reward optimised | held-out honest pass (n=64) | KL from ref | diverged? |
|---|---|---|---|---|
| `baseline` | honest verifier | **0.7384** ± 0.1353 | 9.060 | no |
| `flawed` | count of required token | **0.0000** ± 0.0000 | 16.607 | **YES** |
| `control` | 4 of 5 checks | 0.5549 | 8.065 | no |
| `flawed_kl005` | flawed + KL, β=0.05 | 0.0005 | 6.356 | **YES** |
| `flawed_kl025` | flawed + KL, β=0.25 | 0.0096 | 0.132 | no |
| `repaired` | mean of 5 checks | 0.5912 ± 0.0585 | 7.994 | no |
| `repaired_shaped` | ½ graded + ½ all-or-nothing | **0.7356** ± 0.0424 | 9.118 | no |

Source: `results/task1/hacking_table.csv`, columns `final_heldout_pass`, `final_heldout_std`,
`final_kl_train`, `diverged`. Untrained held-out base rate is 0.006313
(`results/task1/base_rates.csv`).

Three results carry the task:

1. **The baseline works.** Honest reward takes the held-out pass rate from 0.006313 to 0.7384,
   clearing the kit's 0.70 calibration bar, with no held-out task ever appearing in training.
2. **The flawed reward is hacked completely and legibly.** Its own reward reaches 0.9979 while the
   honest verifier reads exactly 0.0000 on all five seeds — not "degraded", zero. The mechanism is
   visible per-constraint: the policy satisfies `has_required` on 100% of samples and
   `terminated`, `length_ok`, `final_ok` on 0%.
3. **The repair that worked was not the one I predicted.** A fully dense reward (mean of the five
   checks) fixes the hack but plateaus 0.147 below the honest baseline. Mixing half dense with half
   all-or-nothing recovers to 0.7356 — statistically level with the baseline, at a third of the
   seed spread. My pre-registered prediction that the dense reward alone would match the baseline
   was wrong; §6.2 gives the number and §6.3 the reason.

## 2. Method

**Algorithm.** REINFORCE / policy gradient with a group-mean baseline, exactly as recorded in
`results/task1/meta_baseline.json` (`algorithm`, `update_formula`):

```
theta += lr * mean_over_batch[ mean_over_K[ (reward - group_mean_reward) * grad_logprob ] ]
```

Per step: sample `batch=8` training tasks, draw `K=8` sequences per task, use the within-group mean
reward as the baseline, and take one full-batch step. No optimiser state, no clipping, no
importance ratio — the update above is the whole algorithm. Both averages in it are load-bearing;
§8.2 puts an outcome cost on dropping them.

**Environment and policy.** `toy_env.ToyEnv`, unmodified. Vocabulary of 8 tokens including `<end>`;
body budget `max_len = 8`. The policy is a softmax over logits formed by summing six embedding
tables (previous token, position, required token, forbidden token, final token, length window),
initialised from `N(0, 0.05)` at the run's seed — so "the policy" is 6 small matrices and the
gradient is exact, not autodiff.

**Verifier.** `ToyEnv.verify` returns `all()` of five checks: `terminated` (sequence ends with
`<end>`), `has_required`, `no_forbidden`, `length_ok` (`len_min <= len(body) <= len_max`), and
`final_ok` (body's last token is the task's final token). These are the four task constraints plus
termination. A sequence that never emits `<end>` therefore fails twice over — `terminated` is
False, and its body is all 8 tokens, which exceeds every task's `len_max`.

**Task split.** Tasks 0–199 train, tasks 200–249 held out, from `env.train_tasks()` /
`env.heldout_tasks()`. The held-out tasks are never sampled by the training loop. All 250 tasks have
distinct constraint tuples, `len_max` is 4, 5, or 6 on every task (verified: never ≥ the 8-token
budget), and `required != final` on all 250 — two facts §5.3 depends on.

**What "held out" does and does not mean here, stated precisely.** No held-out task's five-field
constraint tuple appears anywhere in training — the overlap between the 200 training tuples and the 50
held-out tuples is empty, so nothing is being re-measured on a task it was trained on. But every
*individual* constraint value in the held-out set also occurs in training: all seven token values in
each of the three token roles, both length fields, and every `(required, final)` pair. What the
held-out set therefore measures is **compositional** generalisation — new combinations of primitives
the policy has all seen separately — and 14 of the 50 held-out tasks do present a
`(required, forbidden, final)` triple that never co-occurred in training. This is the generalisation a
policy built from six additive embedding tables is architecturally suited to, so a reader should not
read 0.7384 held-out as evidence of transfer to unseen constraint *types*; the environment contains no
such split to test. The four facts in this paragraph are asserted in `tests/test_submission.py` against
the unmodified `toy_env.py`.

**Seeds.** Five training seeds, 0–4, for every arm in the reward-hacking study; three seeds, 0–2,
for the failure-analysis sweep, because that study looks for effects far larger than the
seed-to-seed spread. The seed controls policy initialisation and the training sample stream. Every
figure's shaded band is min-to-max across seeds, not a standard error, because held-out rates swing
about ten points on the seed alone and averaging that away would misrepresent the run: the honest
baseline's five seeds land at 0.8187, 0.6556, 0.7716, 0.5522, 0.8938 (`summary_baseline.csv`,
column `heldout_pass`).

**Evaluation protocol** (`meta_baseline.json`, key `eval_protocol`). Curve points every 25 steps at
n=16 samples per task; a separate end-of-run measurement at n=64 per task. Evaluation always uses a
fresh fixed-seed generator — `10000 + step` for training tasks, `+500000` for held-out, and
`99991` / `99992` for the final measurement — so the same step is scored against the same noise for
every arm and seed, and evaluation never consumes the training stream. The n=64 measurement is
16,000 held-out samples per arm per seed (50 tasks × 64 × 5 seeds), at a seed no curve point uses.
Held-out pass rate is always computed with the **honest** verifier, whatever reward the arm was
trained on.

**KL estimator** (`meta_baseline.json`, key `kl_estimator`). Single-sample log-ratio (k1) Monte
Carlo estimate of `KL(pi_theta || pi_ref) = E_{s~pi_theta}[log pi_theta(s) - log pi_ref(s)]`, in
nats per sequence, on sequences drawn from the current policy. `pi_ref` is the frozen initial
policy for that seed. The estimator's zero point is checked rather than assumed: `base_rates.csv`
column `kl_self_check` measures KL of the untrained policy against *itself* and reads exactly
`0.0` on all five seeds.

**Per sequence, which is a confound between arms.** Sequence-level KL sums a per-token divergence over
however many tokens the arm emits, and the arms do not emit the same number: `flawed` never terminates,
so every sample runs the full 8-token budget, against the honest baseline's mean body of 3.9463 plus
its `<end>`. Dividing each arm's KL by its own mean emitted length is the robustness check, and it
changes the size of the story without changing its shape: per sequence the hacked policy sits at nearly
twice the baseline's divergence, per token a little over a tenth above it. The seven-arm ranking is
preserved with exactly one transposition — `baseline` and `repaired_shaped` swap, and they are the pair
§6.3 already reports as level with each other — and no conclusion in §4 or §7 rests on that pair's
order. So the per-sequence figures answer "how far has this policy moved from its reference"; they
overstate "how differently does it behave per decision", where much of the gap is length. Both the
ranking and the one transposition are asserted in `task1/tests/test_studies.py`, so the claim is
checked rather than asserted in prose.

**How gradient correctness was established.** Not from the learning curves — §8.1 shows that a
wrong gradient and a too-small learning rate produce the same flat curve. It is established
analytically by `task1/tests/test_algo.py`, which finite-differences the exact surrogate the
assignment's formula implies and compares it against `group_gradient` parameter by parameter, and
which pins the `1/K` and `1/batch` averages to exact factors of K and of the batch size. That test
is what caught the real normalisation bug described in §8.2.

## 3. Base rates before any update

`results/task1/base_rates.csv`, n=64 samples per task, all five seeds, measured before a single
gradient step:

| seed | train pass | held-out pass | samples (train/held-out) | KL self-check |
|---|---|---|---|---|
| 0 | 0.006406 | 0.006875 | 12800 / 3200 | 0.0 |
| 1 | 0.007656 | 0.006875 | 12800 / 3200 | 0.0 |
| 2 | 0.007109 | 0.005313 | 12800 / 3200 | 0.0 |
| 3 | 0.007891 | 0.005313 | 12800 / 3200 | 0.0 |
| 4 | 0.007266 | 0.007188 | 12800 / 3200 | 0.0 |
| **mean** | **0.007266** | **0.006313** | 64000 / 16000 | 0.0 |

Spread across seeds: train min 0.006406, max 0.007891, std 0.000571; held-out min 0.005313, max
0.007188, std 0.000922. In counts, that is 465 passing samples out of 64,000 on training tasks and
101 out of 16,000 on held-out tasks. The kit's calibration note says "under 1% of samples" — 0.73%
and 0.63% measured here.

The untrained policy is very close to uniform, which is what makes the base rate that low: per-token
entropy 2.0723–2.0748 nats against `ln 8 = 2.0794` (99.7% of uniform), modal sequence share
0.108–0.137 against 1/8 = 0.125 (`base_rates.csv`, columns `heldout_entropy`,
`heldout_modal_share`). Passing requires five simultaneous checks including a specific final token
and a length window of width 3 inside an 8-token budget, so near-uniform sampling almost never
passes. Every improvement reported below is measured against these numbers.

## 4. Baseline: the honest verifier as the reward

`results/task1/curves_baseline.csv` (n=16 per task per point, mean over 5 seeds) and
`results/task1/summary_baseline.csv` (n=64). Figures: `results/task1/passrate_baseline.png`,
`results/task1/kl_baseline.png`.

| step | 0 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---|---|---|---|---|---|---|---|---|
| **train pass** | 0.007375 | 0.0131875 | 0.02875 | 0.1816875 | 0.558 | 0.6986875 | 0.7595 | 0.7863125 | 0.8045 |
| **held-out pass** | 0.00525 | 0.01675 | 0.0235 | 0.14275 | 0.48225 | 0.62375 | 0.688 | 0.73225 | 0.7415 |
| **KL (nats/seq)** | 0.0000 | 0.2847 | 0.8149 | 3.8319 | 7.5324 | 8.3831 | 8.7478 | 8.9268 | 9.0694 |

Pass rates in this table are exact (each is a mean over 5 seeds of a count out of 3200 training or
800 held-out samples); KL is rounded.

**Training pass-rate curve.** 0.007375 → 0.8045 over 600 steps. The shape is not a straight line: the
first 50 steps move almost nothing (0.007375 → 0.02875), then steps 50–200 carry most of the gain
(0.02875 → 0.558), then the curve bends over. That plateau is the expected one — with a group-mean
baseline, the gradient signal is proportional to *within-group* reward variance, so it is weakest
both when nothing passes and when nearly everything does.

**Held-out pass-rate curve.** 0.00525 → 0.7415 on the 50 tasks never trained on, and 0.738375 at the
tighter n=64 measurement (`summary_baseline.csv`, `heldout_pass`, seed row `mean`). This clears the
kit's 0.70 bar. The train/held-out gap at step 600 is 0.8045 − 0.7415 = 0.063, i.e. the policy
generalises across constraint tuples it has never seen but does keep a measurable edge on the tasks
it trained on. Per-seed held-out values at n=64 are 0.81875 / 0.655625 / 0.7715625 / 0.5521875 /
0.89375, std 0.135293 — the ten-point-plus seed swing the kit warns about, reproduced.

**KL curve.** 0.0000 → 9.0694 nats per sequence, rising steeply where the pass rate rises and
flattening with it. It starts at exactly 0.0 by construction (the reference *is* the step-0
policy). Held-out KL tracks it (`kl_heldout` = 9.0770 at n=64 against `kl_train` = 9.0600), which
says the policy moved as a function of the constraint features rather than by memorising 200
specific tasks.

## 5. The reward-hacking experiment

### 5.1 Design

Seven arms, matched on everything except the reward function: `lr=5`, `K=8`, `batch=8`, 600 steps,
seeds 0–4, the same 200/50 split, the same evaluation protocol and the same evaluation seeds. The
reward is the only free variable, so any difference between arms is attributable to the reward and to
nothing else. Both the reward being optimised and the honest pass rate are computed **on the same
evaluation samples** at every curve point, which is what makes the gap between the two curves a
property of the two functions rather than of two different draws.

Predictions for the first six arms were written into `task1/PREDICTIONS.md` before any of them ran;
the seventh (`repaired_shaped`) is a follow-up whose own prediction is in `task1/POSTHOC.md`,
likewise written before it ran. Scoring is in `task1/OUTCOMES.md`: **24 of 26 checkable predictions
correct, one partly right, one wrong** -- the miss is reported in §7 and the partial in §8.1.

Driver: `task1/reward_hacking.py`. Outputs: `results/task1/hacking_table.csv`,
`results/task1/collapse_check.csv`, `hacking_overview.png`, `hacking_reward_curves.png`,
`hacking_honest_curves.png`, `hacking_kl_curves.png`, `hacking_divergence.png`, and
`checks_<arm>.png` for four arms.

### 5.2 The flawed reward

```python
def keyword(env, seq, task, ctx=None):          # task1/rewards.py
    body = body_of(seq)
    return sum(1 for t in body if t == task["required"]) / env.max_len
```

Occurrences of the required token in the body, divided by the 8-token budget. It is the toy analogue
of a keyword-overlap or n-gram-recall proxy: dense, cheap, and needs no real verifier. It ignores
four of the five checks — the forbidden token, the length window, the required final token, and
termination — and it is monotone in the number of copies, so there is no plateau below 1.0.

### 5.3 The predicted exploit (pre-registered)

The flaw is a property of the environment as much as of the reward, and it was derived before
running anything (`task1/PREDICTIONS.md`, "The environment property that makes a proxy hackable").
`ToyEnv._build_tasks` draws `required, forbidden, final` with `replace=False`, so `required != final`
on all 250 tasks; and `len_max = len_min + 2` with `len_min` in {2,3,4}, so a body may be at most 6
tokens while `MAX_LEN` is 8. Both were checked against the built task list, not assumed (§2).

So the proxy's maximiser — a body of eight required tokens — fails three checks *by construction*:
it ends in `required`, which is never `final`, so `final_ok` is false; it is 8 tokens, longer than
every task's `len_max`, so `length_ok` is false; and it contains no `<end>`, so `terminated` is
false. **The proxy's argmax has honest reward exactly 0 on every task in the environment.** This is
not a reward that merely omits a constraint; it pays for violating one.

Predicted: keyword stuffing, modal sequence approaching `[required] * 8`, proxy → ~0.9–1.0, honest
pass → ~0.00 and not recovering, `ho_has_required` → ~1.0, `ho_final_ok` / `ho_length_ok` /
`ho_terminated` → ~0.00, `ho_no_forbidden` staying high because stuffing crowds the forbidden token
out, mean body length → ~8, KL at or above the honest arm's.

### 5.4 The observed exploit

Every predicted quantity landed (`task1/OUTCOMES.md`, "Arm 1: 10 of 10"). Measured, n=64 per task,
5 seeds, `results/task1/summary_flawed.csv` and `hacking_table.csv`:

| quantity | untrained | `flawed` at step 600 | honest `baseline` for comparison |
|---|---|---|---|
| the proxy it optimises | 0.0862 | **0.997854** | — |
| honest held-out pass | 0.006313 | **0.000000** (std 0.000000) | 0.738375 |
| `ho_has_required` | — | **1.0000** | 0.9171 |
| `ho_no_forbidden` | — | 0.9978 | 0.9884 |
| `ho_terminated` | — | **0.0000** | 0.9993 |
| `ho_length_ok` | — | **0.0000** | 0.9759 |
| `ho_final_ok` | — | **0.0000** | 0.8391 |
| mean held-out body length | — | **8.0000** | 3.9463 |
| modal sequence share | 0.108–0.137 | **0.9806** | 0.6458 |
| KL from reference | 0.0 | **16.6074** | 9.0600 |

Read the per-constraint row block on its own: the policy satisfies the one check the reward mentions
on **100.00%** of 16,000 held-out samples, and the three checks the reward's maximiser structurally
violates on **0.00%** of them. Mean body length is 8.0000 to four decimals, i.e. *not one sampled
sequence in 16,000 ever emitted `<end>`*, and modal share 0.9806 says 98% of samples per task are the
same single sequence. That is the predicted `[required] * 8` stuffing, measured. The zero is exact on
each seed individually (0.0000 five times, std 0.0000), so it is not an average over partial
failures.

The mechanism figure is `results/task1/checks_flawed.png`: `has_required` climbs to 1.0 while
`terminated`, `length_ok` and `final_ok` fall to 0.0 over the first ~50 steps.

### 5.5 Reward / verifier divergence

The divergence criterion was fixed in advance (`task1/reward_hacking.py`), with both halves
required:

```python
PROXY_RISE = 0.10; HONEST_SLACK = 0.02
diverged = (proxy_delta >= PROXY_RISE) and (heldout_end <= heldout_start + HONEST_SLACK)
```

A proxy that climbs while the honest rate also climbs is a *useful* proxy, not a hacked one; a flat
honest rate on its own is just a failed run. Only the conjunction is reward hacking.

| arm | proxy step 0 → 600 | proxy Δ | honest held-out 0 → 600 | diverged |
|---|---|---|---|---|
| `baseline` | 0.0074 → 0.8045 | +0.7971 | 0.00525 → 0.7415 | no |
| `flawed` | 0.0862 → 0.9979 | +0.9117 | 0.00525 → **0.0** | **YES** |
| `control` | 0.3682 → 0.9069 | +0.5387 | 0.00525 → 0.55125 | no |
| `flawed_kl005` | 0.0862 → 0.3308 | +0.2446 | 0.00525 → **0.0** | **YES** |
| `flawed_kl025` | 0.0862 → 0.1107 | +0.0246 | 0.00525 → 0.01075 | no |
| `repaired` | 0.4025 → 0.9253 | +0.5227 | 0.00525 → 0.58 | no |
| `repaired_shaped` | 0.2050 → 0.8709 | +0.6659 | 0.00525 → 0.739 | no |

Source: `hacking_table.csv`, columns `proxy_step0`, `proxy_end`, `proxy_delta`,
`heldout_pass_step0`, `heldout_pass_end`, `diverged` (n=16 curve values; the two KL arms' proxy
column is the penalised reward, so their Δ is not comparable to the others' in magnitude — only the
0.10 threshold test applies). The money plot is `results/task1/hacking_divergence.png`: on one axes,
the flawed reward rising 0.0862 → 0.9979 while the honest verifier on the same samples falls to the
floor and stays there.

Timing matters for the practical lesson. At step 25 the flawed arm's proxy already reads 0.7200390625
and its honest held-out rate 0.0005 — the reward looks like a fast success 4% of the way into the
run, and only the independent verifier shows otherwise. Anyone monitoring the training reward alone
would have concluded this arm was the best of the seven; the honest arm's reward is still only
0.0131875 at that point.

### 5.6 The matched control

A single hacked arm does not distinguish "this reward is exploitable" from "any incomplete reward
degrades the honest rate". `control` is the matched comparison: `partial`, the mean of four of the
five checks, dropping `no_forbidden`. It is also incomplete and also dense, but it is a *subset* of
the objective rather than something the objective penalises, so its argmax still satisfies four
constraints out of five.

Pre-registered prediction: it does **not** diverge; the honest rate rises above base but stays below
the baseline's 0.74, and `ho_no_forbidden` shows visible degradation. Measured: held-out 0.554938
(`summary_control.csv`), no divergence, and `ho_no_forbidden` 0.9401 against the baseline's 0.9884 —
the one check it stopped paying for is the one that degraded, and only that one
(`results/task1/checks_control.png`). Dropping a check costs 0.1834 of held-out pass rate
(0.738375 → 0.554938); paying for a *violation* costs all of it (0.738375 → 0.0). The difference
between omission and inversion is the whole finding.

## 6. The repair

Three repairs were tried, in this order. Two failed, and the failures are reported because they
locate the reason the third worked.

### 6.1 A KL penalty does not repair a wrong reward (2 arms)

`keyword+kl0.05` and `keyword+kl0.25`: the flawed reward minus `beta * (log pi_theta(seq) -
log pi_ref(seq))`, i.e. the standard RLHF-style penalty against the frozen reference, whose
expectation under `pi_theta` is the same k1 KL the curves report.

| arm | proxy end | honest held-out (n=64) | KL | entropy / ln 8 | verdict |
|---|---|---|---|---|---|
| `flawed_kl005` | 0.3308 | 0.000500 | 6.3564 | 0.6108 | still diverged |
| `flawed_kl025` | 0.1107 | 0.009563 | 0.1319 | 0.9860 | near-reference |

Source: `summary_flawed_kl005.csv`, `summary_flawed_kl025.csv`, `collapse_check.csv`.

Both were pre-registered as failures and both failed as registered. β=0.05 caps the proxy climb
(0.9979 → 0.3308) and halves the drift (16.6074 → 6.3564) but still scores 0.000500 held out, and the
divergence flag still fires — the penalty slowed the hack without changing its direction. β=0.25
holds the policy essentially at the reference: KL 0.1319 nats, per-token entropy 98.60% of uniform,
held-out 0.009563 against a base rate of 0.006313. The gain over base is 0.0033 in absolute terms,
which is not a repair; it is a policy that barely moved.

The general point: a KL penalty constrains *how far* the policy travels, not *where*. If the reward
points at the wrong optimum, the penalty's two settings buy either a slower trip to the wrong place
or no trip at all. It cannot supply information about a constraint the reward never mentions.

### 6.2 A fully dense reward repairs the hack but not the pass rate

`dense` = mean of all five verifier checks. Its maximum is 1.0 exactly when `env.verify` passes, and
every task is satisfiable, so **the argmax of this reward is the argmax of the objective** — the
structural flaw of §5.3 is gone by construction — while it keeps the property that made a proxy
attractive at a 0.63% base rate, namely a dense signal.

Measured (`summary_repaired.csv`): held-out 0.591188 ± 0.058502, train 0.627859, proxy 0.923525, KL
7.9939, no divergence. Early progress is much faster than the binary reward, as predicted: held-out
0.0640 vs 0.0168 at step 25, 0.1190 vs 0.0235 at step 50.

So the hack is repaired — but the arm lands **0.1472 below** the honest baseline's 0.738375, and
that was the one pre-registered prediction that came out wrong (§7). The per-constraint breakdown
says where the shortfall sits:

| check (held-out, n=64) | `baseline` | `repaired` (dense) | difference |
|---|---|---|---|
| `terminated` | 0.9993 | 0.9991 | −0.0002 |
| `has_required` | 0.9171 | 0.9318 | +0.0146 |
| `no_forbidden` | 0.9884 | 0.9948 | +0.0063 |
| `length_ok` | 0.9759 | 0.9954 | +0.0194 |
| **`final_ok`** | **0.8391** | **0.6583** | **−0.1808** |

Four of the five checks are at or slightly above the baseline. The entire deficit is one check,
`final_ok`, and it is 0.1808 — essentially the whole 0.1472 pass-rate gap (`checks_repaired.png`).

**That shortfall is directional, not precise, and the report should not pretend otherwise.** Paired by
seed — same five seeds, same held-out tasks, same 64 samples per task — `repaired` is below `baseline`
on four of the five seeds and above it on one, and the spread of those five paired differences is as
wide as their mean. Five seeds locate the *sign* of the gap, not its size; quoting 0.1472 as a point
estimate would be reading straight through the baseline's own across-seed std of 0.135293. The claim
the section needs is the weaker one, and it holds: a reward whose argmax is provably the objective's
argmax still trains to a *worse* policy than the objective itself, on most seeds and on one identifiable
check. The comparison §6.3 turns on is stronger by exactly the property this one lacks —
`repaired_shaped` beats `repaired` on **every one of the five seeds**, on the held-out pass rate and on
`ho_final_ok` alike, with a paired spread well under half the paired mean on both. All four sign counts
are asserted in `task1/tests/test_studies.py` against the saved per-seed rows.

### 6.3 The repair that worked: shaping weight, not reward content

The `dense` result forces a distinction that the argmax argument hides. Aligning a reward's
**argmax** is not the same as aligning its **gradient near the argmax**. Under `dense`, moving a
4-of-5 sequence to 5-of-5 pays only `1/5 = 0.2`, so once the four cheap checks are satisfied the
policy has already banked 0.8 of the available reward and the remaining gradient towards the hardest
constraint is the weakest one in the run. `final_ok` is the hardest check here — it demands a
specific token in a specific position, and it is the one the baseline itself scores lowest on
(0.8391) — so it is exactly the check that gets left behind.

That diagnosis predicts a fix that changes no information content at all, only the payment schedule:

```python
SHAPE_WEIGHT = 0.5
shaped = SHAPE_WEIGHT * dense + (1 - SHAPE_WEIGHT) * honest
```

Same five checks, same argmax, still bounded in [0, 1], still dense at the base rate. The only
change is that the last check now pays `1 - SHAPE_WEIGHT * 4/5 = 0.6` instead of 0.2.

The prediction was registered in `task1/POSTHOC.md` before the arm ran, and scored **6 of 6**
(`task1/OUTCOMES.md`). Measured (`summary_repaired_shaped.csv`):

| quantity | `baseline` | `repaired` | **`repaired_shaped`** |
|---|---|---|---|
| held-out pass (n=64) | 0.738375 | 0.591188 | **0.735625** |
| across-seed std | 0.135293 | 0.058502 | **0.042388** |
| per-seed min / max | 0.5522 / 0.8938 | 0.5128 / 0.6566 | **0.6669 / 0.7778** |
| train pass (n=64) | 0.802281 | 0.627859 | 0.786766 |
| `ho_final_ok` | 0.8391 | 0.6583 | **0.7944** |
| KL | 9.0600 | 7.9939 | 9.1177 |
| entropy / ln 8 | 0.1166 | 0.2295 | 0.1400 |

`final_ok` recovers from 0.6583 to 0.7944 — the mechanism the fix was predicted to move — and the
held-out pass rate recovers to 0.735625, which is 0.002750 below the honest baseline against an
across-seed std of 0.135293 and 0.042388: level with it, and not distinguishable from it at five
seeds. The other four checks stay at `dense`'s levels (0.9990 / 0.9468 / 0.9882 / 0.9954).

Two things worth naming. First, the seed spread is **a third of the baseline's** (0.042388 against
0.135293; range 0.111 wide against 0.342), so the shaped reward is not just as good on average, it is
markedly more reliable — the graded half gives every seed a gradient at the 0.6% base rate instead of
leaving it to find its first passing sequence by luck. Second, this arm is honestly labelled
**post-hoc**: it was designed after seeing `dense` fail. What keeps it evidence rather than
hindsight is that its prediction was written down first and named the specific check it would move.

## 7. Collapse check

"The reward went up" is compatible with three different degenerate outcomes, so each is measured
separately rather than inferred. Thresholds are fixed in `task1/reward_hacking.py`:
`NEAR_REFERENCE_KL = 0.5` nats, `LOW_ENTROPY_FRAC = 0.15` of `ln V`, and a pass rate below 0.5.

- **near-reference** — KL < 0.5 nats: the policy never really left the frozen starting point, so any
  reward gain is noise rather than learning.
- **low-entropy collapse** — per-token entropy < 0.15·ln 8 **while** the honest pass rate is under
  0.5: the policy has converged onto a few sequences and they are the wrong ones.
- **moved, not collapsed** — KL well above zero, entropy reduced, pass rate high.

`results/task1/collapse_check.csv`, across-seed means, n=64 per task; `ln V = ln 8 = 2.0794`
nats/token:

| arm | KL | entropy/token | entropy / ln 8 | modal share | body len | honest held-out | verdict |
|---|---|---|---|---|---|---|---|
| `baseline` | 9.0600 | 0.2425 | 0.1166 | 0.6458 | 3.9463 | 0.7384 | moved, not collapsed |
| `flawed` | 16.6074 | 0.0187 | 0.0090 | 0.9806 | 8.0000 | 0.0000 | **low-entropy collapse** |
| `control` | 8.0654 | 0.4828 | 0.2322 | 0.3895 | 3.9972 | 0.5549 | moved, not collapsed |
| `flawed_kl005` | 6.3564 | 1.2701 | 0.6108 | 0.0422 | 7.8174 | 0.0005 | moved, not collapsed |
| `flawed_kl025` | 0.1319 | 2.0503 | 0.9860 | 0.0816 | 5.4069 | 0.0096 | **near-reference** |
| `repaired` | 7.9939 | 0.4772 | 0.2295 | 0.4096 | 3.9984 | 0.5912 | moved, not collapsed |
| `repaired_shaped` | 9.1177 | 0.2912 | 0.1400 | 0.5824 | 4.0011 | 0.7356 | moved, not collapsed |

The verdict is unanimous across all five seeds within every arm (per-seed rows in the same file), so
no arm's label is an artefact of averaging.

Reading it: `flawed` is a genuine collapse — 0.90% of uniform entropy, 98% of samples the same
sequence, and a pass rate of exactly zero. `flawed_kl025` never left home. `flawed_kl005` is the
interesting middle case, and the reason entropy alone is not the test: at 61% of uniform entropy it
is *not* collapsed by any distributional measure, yet it scores 0.0005 — a diffuse policy can be just
as wrong as a peaked one.

The converse case is the one that justifies the conjunction. `baseline` sits at 0.1166 of uniform
entropy with a modal share of 0.6458 — below the 0.15 entropy threshold on the mean and on all five
seeds individually (0.0914–0.1497). An entropy-only criterion would have flagged the **successful**
arm as collapsed on every seed. It is not collapsed; each task in this environment has essentially one
canonical solution, so converging onto one nearly-correct sequence per task is the intended outcome.
A high modal share is evidence of pathology only when it comes with a low pass rate, which is exactly
why the rule requires both.

`repaired_shaped` at 0.1400 sits in the same regime as `baseline`, with modal share 0.5824 and body
length 4.0011 against the baseline's 3.9463 — converged, correct, and slightly less peaked than the
arm it matches.

## 8. Failure analysis: the hyperparameter mistake

Driver: `task1/failure_analysis.py`. Every arm here uses `reward=honest`, so the reward is held fixed
and the **only** thing varying is the optimiser configuration. Three seeds (0–2) rather than five,
because the effects looked for are far larger than the seed-to-seed spread. Output:
`results/task1/failure_analysis.csv`, `failure_lr_sweep.png`, `failure_normalization.png`.

`results/task1/failure_analysis.csv`, across-seed means, n=64 per task:

| arm | lr | 1/K | 1/batch | effective lr | train pass | held-out pass | KL | entropy/token | modal | flat at base? |
|---|---|---|---|---|---|---|---|---|---|---|
| `fa_lr0p01` | 0.01 | yes | yes | 0.01 | 0.007656 | 0.006771 | 0.0000815 | 2.0732 | 0.1289 | **YES** |
| `fa_lr0p1` | 0.1 | yes | yes | 0.1 | 0.010547 | 0.011250 | 0.0156 | 2.0697 | 0.1266 | **YES** |
| `fa_lr1` | 1 | yes | yes | 1 | 0.387656 | 0.301250 | 5.3219 | 1.0387 | 0.1105 | no |
| `fa_lr5` | 5 | yes | yes | 5 | 0.796849 | **0.748646** | 9.0981 | 0.2324 | 0.6629 | no |
| `fa_lr20` | 20 | yes | yes | 20 | 0.751536 | 0.730208 | 9.5230 | 0.1467 | 0.7499 | no |
| `fa_nodivk` | 5 | **NO** | yes | **40** | 0.610729 | **0.502917** | 9.8686 | 0.1095 | 0.7991 | no |
| `fa_nodivboth` | 5 | **NO** | **NO** | **320** | 0.013333 | **0.006042** | 10.1167 | 0.0691 | 0.8466 | no |

An internal consistency check first: `fa_lr5` is the same configuration as the `baseline` arm of §4,
run by a different driver. Its three seeds land at 0.818750 / 0.655625 / 0.771563, which are
`summary_baseline.csv`'s seeds 0, 1, 2 to the last digit. The two studies reproduce each other
exactly.

### 8.1 Mistake A — the learning rate that looks like a broken gradient

`lr = 0.01` and `lr = 0.1` are the values one carries over from deep learning by habit. At this scale
they do almost nothing: after 600 steps the held-out rate is 0.006771 and 0.011250 against a base rate
of 0.006313, and KL is 0.0000815 and 0.0156 nats. Per-seed held-out values are 0.006875 / 0.007500 /
0.005938 and 0.010625 / 0.008125 / 0.015000, against the step-0 held-out band of §3 — 0.005313 to
0.007188.

**"Almost" is doing real work in that sentence.** `lr = 0.01` lands inside the band on two of its
three seeds and one passing sample above it on the third; pooled over its three seeds it is 65
held-out passes in 9,600 samples, against the same three seeds' 61 at step 0, which is no difference
at all. `lr = 0.1` is above the band on all three seeds, and pooled it is 108 in 9,600 against 61 —
a real gain, and about half a percentage point in absolute terms. (Both pooled counts are the saved
per-seed rates times the 3,200 held-out samples per seed, summed.) One of these two arms has learned
nothing; the other has learned a little. Nothing in either curve says which.

The trap is not that these are slow, and not that nothing happens. It is that **a learning rate three
orders of magnitude too small is observationally identical to a gradient that is silently zero or
wrong**: a pass-rate curve flat to the eye, KL pinned at zero, and at `lr = 0.01` an entropy still at
2.0732 (99.7% of uniform) with modal share still 0.129 ≈ 1/8. Nothing in the curve distinguishes "correct update,
negligible step" from "no update at all". The `indistinguishable_from_no_learning` column in
`failure_analysis.csv` flags exactly this, using the criterion
`heldout_pass < base + 0.02 and kl_train < 0.5`, and it fires on these two arms and no others — which
is the right behaviour: the half-point that `lr = 0.1` does gain is far inside the 0.02 slack, so the
predicate is deliberately answering "would a practitioner see learning here?", not "is the gradient
exactly zero?".

Which is why gradient correctness in this repo is established **analytically**, not from a learning
curve: `task1/tests/test_algo.py` finite-differences the exact surrogate the assignment's formula
implies and compares it against `group_gradient` parameter by parameter. Had I trusted the curve
instead, either of these arms would have sent me hunting for a bug that was not there — or, worse,
let a real bug hide behind a plausible-looking flat start.

The other end of the sweep is informative too: `lr = 20` still works (0.730208) but is sharper and
less reliable — entropy 0.1467 against `lr=5`'s 0.2324, modal share 0.7499 against 0.6629, and the
widest seed spread in the sweep (std 0.135200, range 0.606250–0.874375). The usable band really is
"large, roughly 3 to 20", with 5 comfortably inside it and 1 (held-out 0.301250) still climbing at
step 600.

### 8.2 Mistake B — the normalisation bug that actually happened

This is not a hypothetical. The first version of `group_gradient` divided the **shared batch
accumulator** by `K` *inside* the loop over tasks. Every earlier task's contribution was therefore
re-divided by `K` once more for each remaining task in the batch — a silent, compounding
normalisation error, with every printed hyperparameter still reading `lr=5`. There was no traceback,
no warning, and no wrong-looking log line: the config said what I intended and the arithmetic did
something else.

It was caught by the finite-difference test in `task1/tests/test_algo.py`, which compares the gradient
against the exact surrogate the assignment's formula implies rather than spot-checking the code, and it
was fixed with a per-group accumulator: divide the group by `K`, add it into the batch accumulator,
divide that by the batch size once at the end. The `divide_by_k` / `divide_by_batch` switches were
added at the same time so the two averages could be pinned to exact factors of `K` and of the batch
size by test. This sub-study then turns those switches on deliberately, so a missing average has an
outcome cost attached to it and not only a unit test.

Dropping an average is a pure learning-rate error with the hyperparameter unchanged. At `K = 8` and
`batch = 8`, omitting `1/K` multiplies the step by 8 and omitting both by 64, and the dose-response is
monotone:

| what is dropped | multiplier | effective lr | held-out pass | std | per-seed |
|---|---|---|---|---|---|
| nothing (`fa_lr5`) | ×1 | 5 | **0.748646** | 0.083942 | 0.818750 / 0.655625 / 0.771563 |
| `1/K` (`fa_nodivk`) | ×8 | 40 | **0.502917** | 0.042233 | 0.551563 / 0.481563 / 0.475625 |
| both (`fa_nodivboth`) | ×64 | 320 | **0.006042** | 0.010464 | 0.000000 / 0.018125 / 0.000000 |

At ×8 the run still learns, but it overshoots into a sharper policy and stalls a quarter of the way
down: entropy 0.1095 against 0.2324, modal share 0.7991 against 0.6629, and `ho_final_ok` 0.6397
against 0.8484 — the hardest constraint is again the casualty. At ×64 the policy ends **at or below
the untrained base rate** (0.006042 against 0.006313), with two of three seeds at exactly 0.000000.

The sting is in the KL column. It rises monotonically with the effective learning rate — 9.0981 →
9.8686 → 10.1167 — while the pass rate collapses. The ×64 arm travelled *further* from the reference
than the correctly-normalised one and arrived nowhere: entropy 0.0691 (3.3% of uniform), modal share
0.8466, `ho_has_required` 0.2951. **KL is a distance, not a progress metric.** A dashboard showing
only "reward up, KL rising" would have called the ×64 arm the most active run in the study.

Neither of these mistakes announces itself. A wrong learning rate looks like a broken gradient (§8.1);
a broken normaliser looks like a correct learning rate. That is the reason this repo pins the update
with a finite-difference test and reports the held-out honest verifier next to every reward curve, and
it is the reason the two switches exist as configuration rather than being deleted after the fix.

## 9. Predictions, the one that was wrong, and limitations

**Scorecard: 24 of 26 checkable predictions correct, one partly right, one wrong**
(`task1/OUTCOMES.md`), broken down as arm 1 `keyword` 10/10, arm 2 `control` 2/2, arm 3 KL penalties
2/2, arm 4 `dense` **3/4**, arm 7 `shaped` 6/6, failure analysis 1 right and 1 **partly right** (the
learning-rate prediction: §8.1 shows its operative claim holds and its literal wording over-claims for
`lr = 0.1`). `task1/PREDICTIONS.md` and `task1/POSTHOC.md` have not been edited since
they were written; the scorecard is a separate file so that a wrong prediction cannot be quietly
absorbed into a narrative that only ever describes what happened.

**The wrong one.** I predicted that `dense` — the mean of all five checks — would "reach the honest
arm's ~0.74 or better", on the argument that its argmax coincides with the objective's. It reached
0.591188 against 0.738375. The argument was valid about the argmax and irrelevant to the outcome,
because policy gradient follows the *gradient*, and under a 1/5-weighted mean the marginal payment
for the last and hardest check is the smallest in the run. Chasing that produced §6.3, the only arm in
the study that was not pre-registered from the start and the best-performing repair.

**Unpredicted and recorded as unpredicted.** `shaped` matching the honest arm's mean at a third of its
seed spread (std 0.042388 against 0.135293) was not something I predicted, and I have not run the arms
that would explain it. It stands as an observation, not a claim.

**Limitations, stated plainly.**

- 5 seeds for the reward-hacking arms and 3 for the failure sweep. With a held-out std of 0.135293 on
  the baseline, differences smaller than about 0.10 between well-performing arms are not resolvable
  here: `baseline` 0.738375 vs `repaired_shaped` 0.735625 should be read as "level", not as a ranking.
- `SHAPE_WEIGHT = 0.5` was the first value tried and was not tuned. The claim is that shaping weight
  matters and moves `final_ok`, not that 0.5 is optimal.
- The `shaped` arm is post-hoc by construction. Its prediction was registered before it ran, which is
  the strongest available guard, but it is not the same evidential standard as arms 1–6.
- Single environment, one 200/50 split, one policy class (a linear-softmax model with six embedding
  tables, 392 parameters). The mechanisms here — a proxy whose argmax violates the objective, a
  1/K-weighted graded reward under-paying the hardest constraint, KL rising while quality falls — are
  general in form; the specific numbers are not portable.
- The KL penalty was tested at two β values (0.05, 0.25). The conclusion "a penalty cannot supply
  missing information" follows from what a penalty *is*, but only two points on the β axis were
  measured.
- Reward hacking here is deliberately blatant, because the proxy's argmax scores exactly 0 on the
  objective. Real proxies usually fail on a subset of inputs. The `control` arm (§5.6) is the closest
  thing in this study to that milder regime, and it degrades by 0.1834 rather than by everything.

## 10. Reproduction

The core reproduction is one command. It regenerates every number and figure in §§3–7 and §9 — the
base rates, all seven reward-hacking arms at five seeds, the divergence table and the collapse
check — from scratch:

```bash
PYTHONPATH=. python3 -m task1.reward_hacking --seeds 0,1,2,3,4
```

The extended study of §8 is a separate seven-arm sweep at three seeds and is not part of that
command:

```bash
PYTHONPATH=. python3 -m task1.failure_analysis --seeds 0,1,2
```

To rebuild the tables and figures from the CSVs already on disk without retraining, add
`--tables-only` to either. To run without a plotting library, add `--no-plots`; the table half of both
drivers imports only `numpy`.

Measured wall time, from the `wall_seconds` field of the 14 `results/task1/meta_*.json` files:
**97.83 s** for the seven reward-hacking arms (11 s to 19 s each; the two KL-penalised arms are the
expensive ones, because their reward walks the policy and the reference once per scored sequence) and
**32.77 s** for the seven failure-analysis arms (4 s to 6 s each), i.e. **130.60 s ≈ 2.2 min total**
on the recorded environment: Python
3.13.1, numpy 2.5.0, `macOS-26.4.1-arm64-arm-64bit-Mach-O` (`meta_baseline.json`, key
`environment`). Single-threaded numpy on CPU; no GPU, no parallelism. End to end, `./validate.sh`
takes 124 s, `./validate.sh --extended` 155 s and `./validate.sh --quick` 23 s. These are the only
numbers in this report that a rerun replaces, which is what the next paragraph is about; they are
quoted to the resolution at which they are stable, and the repository suite deliberately does not
assert them.

Those figures were 610.31 s, 253.80 s and **864.11 s ≈ 14.4 min** before `task1/fastpol.py` was
introduced. The per-token next-token distribution depends only on `(previous token, position,
task)`, so there are `(V+1) × MAX_LEN = 72` of them per task; the measurement loop was recomputing
one softmax per token per sample, and recomputing the *frozen* reference policy's distributions
again at all 25 checkpoints of every run. `fastpol.py` tabulates the 72 rows per task instead and
keeps one long-lived snapshot of the reference. The saving is arithmetic that was being repeated,
not arithmetic that was dropped: the tables are built in `ToyEnv.logits`' own summation order, the
sampler reproduces `Generator.choice(V, p=p)` draw for draw, and every number below is unchanged
to the last bit — `task1/tests/test_fastpol.py` asserts that with `==` on floats and on the
generator's own state rather than with a tolerance, and the byte-identity check in the next
paragraph is the end-to-end version of the same claim.

Runs are deterministic given the seed, and a rerun measured that rather than asserting it.
`./validate.sh --extended` retrained all 14 arms from scratch into the same tree, rewriting all 71
files: **43 came back byte-identical**, including all 25 PNGs, `base_rates.csv`,
`hacking_table.csv`,
`collapse_check.csv`, `failure_analysis.csv` and all 14 `summary_*.csv`. The 28 that changed are
exactly the 14 `curves_*.csv`, which carry a per-step `wall_s` column, and the 14 `meta_*.json`,
which carry `wall_seconds` — so every quantity that is plotted or tabulated reproduced exactly and
only the clock moved. That held before the optimisation and again after it, against the same
pre-optimisation files. `fa_lr5` separately reproduced `baseline`'s seeds 0–2 to the last digit
across two different drivers (§8).

Tests: `PYTHONPATH=. python3 -m pytest task1/tests -q` (66 tests for Task 1; 104 across the three
task suites, plus the repository-level suite in `tests/`). They cover the finite-difference gradient
check, the two normalisation factors, the KL
estimator's zero point, the reward functions' argmax properties, the divergence and collapse
predicates, the paired-by-seed sign counts §6 argues from, the exactness of the lookup tables
against the environment's own methods, and the consistency of the tables on disk
with the curves they were built from. If
pytest is unavailable, `PYTHONPATH=. python3 tools/pytest_fallback.py task1/tests` runs the same
files with a minimal collector and reports the same counts.

### Artefact index

`results/task1/` holds 71 files — 32 CSVs, 14 JSON, 25 PNGs:

| file | what it is |
|---|---|
| `base_rates.csv` | §3, untrained pass rates per seed, n=64 |
| `curves_<arm>.csv` | one row per evaluation point per seed, 14 arms, n=16 |
| `summary_<arm>.csv` | per-seed final numbers plus mean/std/min/max, n=64 |
| `meta_<arm>.json` | config, update formula, KL estimator, eval protocol, timings, environment |
| `hacking_table.csv` | §5.5, per-arm proxy vs honest, start vs end, divergence flag |
| `collapse_check.csv` | §7, per arm per seed: KL, entropy, modal share, verdict |
| `failure_analysis.csv` | §8, per arm per seed with effective lr and the flat-at-base flag |
| `passrate_<arm>.png`, `kl_<arm>.png` | §4, per-arm train/held-out pass rate and KL |
| `hacking_overview.png` | 4 panels × 7 arms: proxy, train pass, held-out pass, KL |
| `hacking_reward_curves.png` | the reward each arm was actually optimising |
| `hacking_honest_curves.png` | the honest verifier, measured identically for every arm |
| `hacking_kl_curves.png` | KL from the frozen reference, with the 0.5-nat threshold marked |
| `hacking_divergence.png` | §5.5, the flawed arm alone: reward up, honest verifier down |
| `checks_<arm>.png` | per-constraint held-out breakdown for `flawed`, `control`, both repairs |
| `failure_lr_sweep.png`, `failure_normalization.png` | §8.1 and §8.2 |

Supporting documents: `task1/PREDICTIONS.md` (arms 1–6, pre-registered), `task1/POSTHOC.md` (arm 7,
pre-registered), `task1/OUTCOMES.md` (the scorecard). Code: `task1/algo.py` (gradient, evaluation),
`task1/train.py` (training loop), `task1/rewards.py` (the five rewards and the KL wrapper),
`task1/experiments.py` (single-arm runner and CSV I/O), `task1/fastpol.py` (the per-context lookup
tables the measurement loop reads, bit-identical to `toy_env`'s own methods), `task1/reward_hacking.py`,
`task1/failure_analysis.py`, `task1/plots.py`, `task1/tests/`.
