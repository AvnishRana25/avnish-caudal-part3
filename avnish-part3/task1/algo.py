"""REINFORCE with a group-mean baseline, plus the measurement machinery for Task 1.

Nothing in here touches `toy_env.py`; the environment, the honest verifier and the exact
log-probability gradient all come from the kit. What this module adds is the objective, the
update, a KL estimator, and the diagnostics used later for the collapse check.

The update is the one the assignment pins down:

    theta += lr * mean_over_batch[ mean_over_K[ (reward - group_mean_reward) * grad_logprob ] ]

Both averages matter. Dropping either one multiplies the effective learning rate by K or by the
batch size, so `group_gradient` takes explicit `divide_by_k` / `divide_by_batch` switches and
`tests/test_algo.py` pins the factor. They default to the correct behaviour.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from task1.fastpol import PolicyTables, TabledEnv
from toy_env import END, V

#: The six parameter tables `ToyEnv.init_policy` returns. Updates must key off exactly these
#: names, because `grad_logprob` returns a dict with the same keys and shapes.
PARAM_KEYS = ("base", "pos", "req", "forb", "fin", "lmin")


def softmax(z):
    """Same algorithm as `toy_env._softmax`, reimplemented so we do not import a private name.

    `tests/test_algo.py::test_our_sequence_logprob_matches_the_environment` asserts the two
    agree to floating-point tolerance, which is what makes the diagnostics below comparable to
    `env.logprob`.
    """
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def zeros_like_policy(pol):
    return {k: np.zeros_like(pol[k]) for k in PARAM_KEYS}


def clone_policy(pol):
    return {k: pol[k].copy() for k in PARAM_KEYS}


def add_scaled_(pol, grad, scale):
    """In-place `pol += scale * grad`."""
    for k in PARAM_KEYS:
        pol[k] += scale * grad[k]
    return pol


# --------------------------------------------------------------------------- the update

def group_gradient(env, pol, groups, *, divide_by_k=True, divide_by_batch=True):
    """The averaged policy-gradient estimate for one batch of task groups.

    `groups` is a list of `(task, seqs, rewards)`, one entry per task in the batch, with `K`
    sequences and `K` scalar rewards each. Sampling is the caller's job so that this function
    is deterministic and can be checked against a numerical gradient.

    Returns `mean_over_batch[ mean_over_K[ (r - group_mean) * grad_logprob ] ]` as a dict with
    `PARAM_KEYS`. A group whose rewards are all equal contributes exactly zero, which is the
    normal case early on: at a 0.63% base pass rate almost every group of 8 is all-zero.
    """
    acc = zeros_like_policy(pol)
    for task, seqs, rewards in groups:
        rewards = np.asarray(rewards, dtype=float)
        adv = rewards - rewards.mean()
        if not np.any(adv):
            continue  # every reward tied: this group's contribution is exactly zero
        grp = zeros_like_policy(pol)
        for seq, a in zip(seqs, adv):
            if a == 0.0:
                continue  # a * grad is exactly zero; skipping it only saves work
            g = env.grad_logprob(pol, task, seq)
            for k in PARAM_KEYS:
                grp[k] += a * g[k]
        if divide_by_k and len(seqs):
            for k in PARAM_KEYS:
                grp[k] /= len(seqs)
        for k in PARAM_KEYS:
            acc[k] += grp[k]
    if divide_by_batch and groups:
        for k in PARAM_KEYS:
            acc[k] /= len(groups)
    return acc


def sample_groups(env, pol, tasks, rng, K, reward_fn, ctx=None):
    """Draw K sequences for each task and score them. Returns `(groups, mean_reward)`.

    `ctx` is handed to the reward untouched; KL-penalised rewards read `pol` and `ref` from it.
    """
    groups, total = [], 0.0
    for task in tasks:
        seqs = [env.sample(pol, task, rng) for _ in range(K)]
        rewards = [float(reward_fn(env, seq, task, ctx)) for seq in seqs]
        groups.append((task, seqs, rewards))
        total += sum(rewards)
    return groups, total / max(1, len(tasks) * K)


def pg_step(env, pol, tasks, rng, K, reward_fn, lr, ctx=None, *, ref_tables=None, **kw):
    """One in-place REINFORCE step over a batch of tasks. Returns the batch mean reward.

    `pol` is read-only until `add_scaled_` at the very end, so the whole sample-and-score phase
    can run off one `PolicyTables` snapshot of it; `ref_tables`, when given, is the caller's
    long-lived snapshot of the frozen reference, which is what the KL-penalised rewards need.
    Both are bit-identical stand-ins for `env` (see `task1/fastpol.py`), so the sequences drawn,
    the rewards scored and the gradient applied are the same objects either way -- and
    `group_gradient` still calls the kit's own `env.grad_logprob`.
    """
    tenv = TabledEnv(env, PolicyTables(env, pol), ref_tables)
    groups, mean_reward = sample_groups(tenv, pol, tasks, rng, K, reward_fn, ctx)
    grad = group_gradient(env, pol, groups, **kw)
    add_scaled_(pol, grad, lr)
    return mean_reward


# ----------------------------------------------------------------------- measurement

def seq_diagnostics(env, pol, ref, task, seq):
    """Walk one sequence once and return `(logp, logp_ref, entropy_sum, n_tokens)`.

    `logp` reproduces `env.logprob`. `entropy_sum` is the sum over positions of the entropy of
    the next-token distribution the policy actually conditioned on, in nats, used as a collapse
    diagnostic. `ref` may be None, in which case `logp_ref` is 0.0.

    `evaluate` below reads the same three quantities out of `PolicyTables.walk` instead of
    calling this per sequence, because the distribution at a given `(prev, t, task)` is the same
    for every sequence that passes through it. This function stays as the scalar reference the
    tables are tested against (`tests/test_fastpol.py`) and is what `tests/test_algo.py` pins
    against `env.logprob`; the two agree exactly, not just closely.
    """
    logp = logp_ref = ent = 0.0
    prev = V
    toks = seq[:env.max_len]
    for t, tok in enumerate(toks):
        p = softmax(env.logits(pol, task, prev, t))
        logp += math.log(p[tok] + 1e-12)
        ent += float(-(p * np.log(p + 1e-12)).sum())
        if ref is not None:
            q = softmax(env.logits(ref, task, prev, t))
            logp_ref += math.log(q[tok] + 1e-12)
        prev = tok
    return logp, logp_ref, ent, len(toks)


CHECK_KEYS = ("terminated", "has_required", "no_forbidden", "length_ok", "final_ok")


def evaluate(env, pol, tasks, *, ref=None, seed, n=16, reward_fn=None, ctx=None,
             ref_tables=None):
    """Score `pol` on `tasks` with a fresh, fixed-seed rng. Never touches the training stream.

    Returns a dict with the honest pass rate, the per-constraint rates, the KL estimate against
    `ref`, two collapse diagnostics, and -- when `reward_fn` is given -- the mean of that reward
    over the very same sequences, as `proxy_reward`. Scoring both on one set of samples is what
    makes the reward-hacking comparison a paired one: any divergence between `proxy_reward` and
    `pass_rate` is a property of the two functions, not of two different draws.

    The rng is reseeded here so that the same `(seed, n)` gives the same evaluation noise for
    every arm and every training seed, which makes curves comparable across arms (common random
    numbers).

    `kl` is the single-sample log-ratio ("k1") Monte-Carlo estimate of
    `KL(pi_theta || pi_ref) = E_{s ~ pi_theta}[log pi_theta(s) - log pi_ref(s)]`,
    in nats per sequence, averaged over the `len(tasks) * n` sequences drawn here.

    `pol` is fixed for the whole call by definition, so the sampling, the log-probabilities and
    the entropies all come from one `PolicyTables` snapshot rather than from a softmax per token
    per sample. `ref_tables` lets the caller hand in a snapshot of the frozen reference once per
    run instead of rebuilding it at every checkpoint. Both are exact stand-ins, and
    `ref is pol` still gives `kl` of exactly 0.0 because it then reuses the one snapshot.
    """
    rng = np.random.default_rng(seed)
    tables = PolicyTables(env, pol)
    if ref is None:
        ref_tables = None
    elif ref is pol:
        ref_tables = tables
    elif ref_tables is None or ref_tables.pol is not ref:
        ref_tables = PolicyTables(env, ref)
    tenv = TabledEnv(env, tables, ref_tables)
    hits = 0
    checks_tot = dict.fromkeys(CHECK_KEYS, 0)
    kl_sum = ent_sum = proxy_sum = 0.0
    tok_total = body_len_total = 0
    modal = 0.0
    for task in tasks:
        counter = Counter()
        for _ in range(n):
            seq = tables.sample(task, rng)
            ok, checks = env.verify(seq, task)
            hits += bool(ok)
            for k in CHECK_KEYS:
                checks_tot[k] += bool(checks[k])
            counter[tuple(seq)] += 1
            body_len_total += len(seq) - 1 if seq and seq[-1] == END else len(seq)
            if reward_fn is not None:
                proxy_sum += float(reward_fn(tenv, seq, task, ctx))
            logp, ent, ntok = tables.walk(task, seq)
            if ref_tables is not None:
                logp -= ref_tables.walk(task, seq)[0]
            kl_sum += logp
            ent_sum += ent
            tok_total += ntok
        modal += max(counter.values()) / n
    total = len(tasks) * n
    out = {"pass_rate": hits / total,
           "proxy_reward": proxy_sum / total if reward_fn is not None else float("nan"),
           "kl": kl_sum / total if ref is not None else float("nan"),
           "entropy_per_token": ent_sum / tok_total,
           "modal_share": modal / len(tasks),
           "mean_body_len": body_len_total / total,
           "n_samples": total}
    for k in CHECK_KEYS:
        out["check_" + k] = checks_tot[k] / total
    return out
