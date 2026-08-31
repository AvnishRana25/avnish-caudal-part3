"""Unit tests for the Task 1 update, its normalization, and the measurement code.

    python3 -m pytest task1/tests -v          # intended runner
    python3 tools/pytest_fallback.py task1/tests    # same tests, stdlib only

The point of the first three tests is the trap the assignment warns about: the update has two
averages in it, and dropping either one silently multiplies the effective learning rate. So the
gradient is checked against a finite-difference gradient of the exact surrogate the formula
implies, and the two ablation switches are pinned to exact factors of K and of the batch size.
"""

from __future__ import annotations

import numpy as np

from toy_env import N_TRAIN, ToyEnv

from task1.algo import (PARAM_KEYS, clone_policy, evaluate, group_gradient, pg_step,
                        seq_diagnostics, softmax, zeros_like_policy)
from task1.rewards import honest
from task1.train import TrainConfig, sample_batch, train


def _fixture(n_tasks=3, K=4, seed=7):
    """A deterministic batch: real sequences from the untrained policy, rewards forced to vary.

    Real rollouts almost never contain a success at the base rate, and a group of tied rewards
    has an exactly zero advantage, so the gradient tests would be testing nothing. Rewards are
    therefore assigned by a fixed pattern rather than by the verifier; `group_gradient` never
    looks at where a reward came from.
    """
    env = ToyEnv()
    pol = env.init_policy(seed=seed)
    rng = np.random.default_rng(seed)
    tasks = env.train_tasks()[:n_tasks]
    groups = []
    for j, task in enumerate(tasks):
        seqs = [env.sample(pol, task, rng) for _ in range(K)]
        rewards = [1.0 if (i + j) % 3 == 0 else 0.0 for i in range(K)]
        groups.append((task, seqs, rewards))
    return env, pol, groups


def _surrogate(env, pol, groups, *, divide_by_k=True, divide_by_batch=True):
    """The scalar whose gradient the update is supposed to be.

    mean_over_batch[ mean_over_K[ (r - group_mean) * logprob(seq) ] ], with the advantages held
    fixed -- which is exactly what REINFORCE does: the baseline is not differentiated through.
    """
    total = 0.0
    for task, seqs, rewards in groups:
        adv = np.asarray(rewards, dtype=float)
        adv = adv - adv.mean()
        inner = sum(a * env.logprob(pol, task, seq) for seq, a in zip(seqs, adv))
        total += inner / len(seqs) if divide_by_k else inner
    return total / len(groups) if divide_by_batch else total


def _numerical_gradient(env, pol, groups, key, cells, eps=1e-5, **kw):
    """Central differences of `_surrogate` at a handful of cells of one parameter table."""
    out = []
    for idx in cells:
        keep = pol[key][idx]
        pol[key][idx] = keep + eps
        hi = _surrogate(env, pol, groups, **kw)
        pol[key][idx] = keep - eps
        lo = _surrogate(env, pol, groups, **kw)
        pol[key][idx] = keep
        out.append((hi - lo) / (2 * eps))
    return np.array(out)


def _nan_safe(d):
    """A dict with nan values replaced by a sentinel, so `==` behaves. nan != nan otherwise."""
    return {k: ("nan" if isinstance(v, float) and v != v else v) for k, v in d.items()}


def _comparable(rows):
    """Rows minus the wall clock, with nan mapped to a sentinel so `==` behaves.

    `batch_reward` is nan at step 0 (no update has happened yet) and nan != nan, so a plain dict
    comparison would report every run as irreproducible.
    """
    return [_nan_safe({k: v for k, v in r.items() if k != "wall_s"}) for r in rows]


def _probe_cells(pol, key, rng):
    """A few (row, col) cells of one table, chosen deterministically."""
    rows, cols = pol[key].shape
    return [(int(rng.integers(rows)), int(rng.integers(cols))) for _ in range(4)]


# ------------------------------------------------------------------ the update is the formula

def test_group_gradient_matches_a_finite_difference_gradient():
    env, pol, groups = _fixture()
    rng = np.random.default_rng(0)
    grad = group_gradient(env, pol, groups)
    for key in PARAM_KEYS:
        cells = _probe_cells(pol, key, rng)
        num = _numerical_gradient(env, pol, groups, key, cells)
        ana = np.array([grad[key][c] for c in cells])
        assert np.allclose(ana, num, rtol=1e-4, atol=1e-7), (key, ana, num)


def test_gradient_is_unchanged_by_adding_a_constant_to_every_reward():
    """The group-mean baseline is what buys this: only reward differences can matter."""
    env, pol, groups = _fixture()
    shifted = [(t, s, [r + 4.25 for r in rs]) for t, s, rs in groups]
    a = group_gradient(env, pol, groups)
    b = group_gradient(env, pol, shifted)
    for key in PARAM_KEYS:
        assert np.allclose(a[key], b[key], rtol=0, atol=1e-12)


def test_dropping_the_k_average_multiplies_the_gradient_by_exactly_k():
    env, pol, groups = _fixture(K=8)
    ref = group_gradient(env, pol, groups)
    bad = group_gradient(env, pol, groups, divide_by_k=False)
    for key in PARAM_KEYS:
        assert np.allclose(bad[key], 8.0 * ref[key], rtol=1e-12, atol=0)


def test_dropping_the_batch_average_multiplies_the_gradient_by_exactly_the_batch_size():
    env, pol, groups = _fixture(n_tasks=5)
    ref = group_gradient(env, pol, groups)
    bad = group_gradient(env, pol, groups, divide_by_batch=False)
    for key in PARAM_KEYS:
        assert np.allclose(bad[key], 5.0 * ref[key], rtol=1e-12, atol=0)


def test_dropping_both_averages_matches_the_unnormalized_surrogate():
    env, pol, groups = _fixture(n_tasks=3, K=4)
    rng = np.random.default_rng(1)
    grad = group_gradient(env, pol, groups, divide_by_k=False, divide_by_batch=False)
    for key in PARAM_KEYS:
        cells = _probe_cells(pol, key, rng)
        num = _numerical_gradient(env, pol, groups, key, cells,
                                  divide_by_k=False, divide_by_batch=False)
        ana = np.array([grad[key][c] for c in cells])
        assert np.allclose(ana, num, rtol=1e-4, atol=1e-7), (key, ana, num)


def test_a_group_with_tied_rewards_contributes_exactly_zero():
    """The all-zero group is the common case at a 0.6% base rate, and it must be inert."""
    env, pol, groups = _fixture(K=6)
    tied = [(t, s, [0.0] * len(s)) for t, s, _ in groups]
    grad = group_gradient(env, pol, tied)
    zero = zeros_like_policy(pol)
    for key in PARAM_KEYS:
        assert np.array_equal(grad[key], zero[key])
    ones = [(t, s, [1.0] * len(s)) for t, s, _ in groups]
    for key in PARAM_KEYS:
        assert np.array_equal(group_gradient(env, pol, ones)[key], zero[key])


def test_one_step_raises_the_logprob_of_the_rewarded_sequence():
    """Direction check on the applied update, independent of the finite-difference test."""
    env = ToyEnv()
    pol = env.init_policy(seed=3)
    task = env.train_tasks()[0]
    rng = np.random.default_rng(3)
    seqs = [env.sample(pol, task, rng) for _ in range(4)]
    while len({tuple(s) for s in seqs}) < 4:  # distinct sequences make the assertion meaningful
        seqs = [env.sample(pol, task, rng) for _ in range(4)]
    winner = seqs[0]
    before = env.logprob(pol, task, winner)
    groups = [(task, seqs, [1.0, 0.0, 0.0, 0.0])]
    from task1.algo import add_scaled_
    add_scaled_(pol, group_gradient(env, pol, groups), 5.0)
    assert env.logprob(pol, task, winner) > before


# ------------------------------------------------------------------------------ measurement

def test_our_sequence_logprob_matches_the_environment():
    env = ToyEnv()
    pol = env.init_policy(seed=11)
    rng = np.random.default_rng(11)
    for task in env.train_tasks()[:5]:
        for _ in range(4):
            seq = env.sample(pol, task, rng)
            logp, _, ent, ntok = seq_diagnostics(env, pol, None, task, seq)
            assert abs(logp - env.logprob(pol, task, seq)) < 1e-9
            assert ntok == len(seq)
            assert 0.0 <= ent <= ntok * np.log(env.V) + 1e-9


def test_softmax_is_a_distribution_and_shift_invariant():
    rng = np.random.default_rng(5)
    z = rng.normal(0, 3, size=8)
    p = softmax(z)
    assert abs(p.sum() - 1.0) < 1e-12 and (p > 0).all()
    assert np.allclose(p, softmax(z + 100.0), rtol=0, atol=1e-12)


def test_kl_of_a_policy_against_itself_is_zero():
    """The k1 estimator has to be exactly 0 where the answer is known, at any n."""
    env = ToyEnv()
    pol = env.init_policy(seed=2)
    m = evaluate(env, pol, env.heldout_tasks()[:8], ref=pol, seed=123, n=4)
    assert abs(m["kl"]) < 1e-12


def test_kl_against_a_different_reference_is_positive_and_finite():
    env = ToyEnv()
    pol, ref = env.init_policy(seed=0), env.init_policy(seed=1)
    m = evaluate(env, pol, env.heldout_tasks()[:16], ref=ref, seed=321, n=8)
    assert np.isfinite(m["kl"]) and m["kl"] > 0.0


def test_evaluate_is_reproducible_and_reports_consistent_counts():
    env = ToyEnv()
    pol = env.init_policy(seed=4)
    tasks = env.heldout_tasks()[:10]
    a = evaluate(env, pol, tasks, ref=pol, seed=777, n=8)
    b = evaluate(env, pol, tasks, ref=pol, seed=777, n=8)
    assert _nan_safe(a) == _nan_safe(b)
    assert a["proxy_reward"] != a["proxy_reward"]  # nan: no reward function was supplied
    assert a["n_samples"] == 80
    assert 0.0 <= a["pass_rate"] <= 1.0
    assert a["pass_rate"] <= min(a["check_" + k] for k in
                                 ("terminated", "has_required", "no_forbidden",
                                  "length_ok", "final_ok"))
    assert 1.0 / 8 <= a["modal_share"] <= 1.0


def test_evaluate_scores_the_proxy_on_the_same_samples_as_the_pass_rate():
    """The paired measurement the reward-hacking claim rests on."""
    from task1.rewards import honest as honest_reward
    env = ToyEnv()
    pol = env.init_policy(seed=4)
    tasks = env.heldout_tasks()[:10]
    m = evaluate(env, pol, tasks, ref=pol, seed=777, n=8, reward_fn=honest_reward)
    plain = evaluate(env, pol, tasks, ref=pol, seed=777, n=8)
    # the honest reward *is* the verifier, so scoring it as a proxy must reproduce the pass rate
    assert abs(m["proxy_reward"] - m["pass_rate"]) < 1e-12
    assert m["pass_rate"] == plain["pass_rate"]  # adding a reward consumes no randomness


def test_evaluate_does_not_mutate_the_policy():
    env = ToyEnv()
    pol = env.init_policy(seed=6)
    snap = clone_policy(pol)
    evaluate(env, pol, env.train_tasks()[:5], ref=pol, seed=1, n=4)
    for key in PARAM_KEYS:
        assert np.array_equal(pol[key], snap[key])


# --------------------------------------------------------------------- the training loop

def test_training_batches_never_touch_heldout_tasks():
    env = ToyEnv()
    train_tasks = env.train_tasks()
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(400):
        batch = sample_batch(rng, train_tasks, 8)
        assert len({t["idx"] for t in batch}) == 8  # distinct tasks within a step
        seen.update(t["idx"] for t in batch)
    assert seen and max(seen) < N_TRAIN
    assert seen.isdisjoint({t["idx"] for t in env.heldout_tasks()})


def test_the_honest_reward_is_the_environment_verifier():
    env = ToyEnv()
    pol = env.init_policy(seed=8)
    rng = np.random.default_rng(8)
    for task in env.train_tasks()[:20]:
        seq = env.sample(pol, task, rng)
        assert honest(env, seq, task) == float(env.verify(seq, task)[0])


def test_the_same_seed_reproduces_the_same_run():
    cfg = TrainConfig(steps=20, eval_every=10, eval_n=4, seed=0)
    a, pol_a, _, _ = train(cfg)
    b, pol_b, _, _ = train(cfg)
    assert _comparable(a) == _comparable(b)
    for key in PARAM_KEYS:
        assert np.array_equal(pol_a[key], pol_b[key])


def test_a_different_seed_gives_a_different_run():
    a, pol_a, _, _ = train(TrainConfig(steps=20, eval_every=10, eval_n=4, seed=0))
    b, pol_b, _, _ = train(TrainConfig(steps=20, eval_every=10, eval_n=4, seed=1))
    assert any(not np.array_equal(pol_a[k], pol_b[k]) for k in PARAM_KEYS)
    assert a[0]["train_pass"] != b[0]["train_pass"] or a[-1]["kl_train"] != b[-1]["kl_train"]


def test_the_reference_policy_stays_frozen_while_the_policy_moves():
    rows, pol, ref, _ = train(TrainConfig(steps=30, eval_every=15, eval_n=4, seed=0))
    env = ToyEnv()
    fresh = env.init_policy(seed=0)
    for key in PARAM_KEYS:
        assert np.array_equal(ref[key], fresh[key])
    assert any(not np.array_equal(pol[key], ref[key]) for key in PARAM_KEYS)
    assert rows[0]["step"] == 0 and rows[0]["kl_train"] == 0.0
    assert rows[0]["batch_reward"] != rows[0]["batch_reward"]  # nan before any update


def test_step_zero_is_measured_before_any_update():
    """rows[0] must be the untrained policy, so every later number shares that denominator."""
    env = ToyEnv()
    rows, _, _, _ = train(TrainConfig(steps=10, eval_every=5, eval_n=8, seed=0))
    untrained = env.init_policy(seed=0)
    ref = evaluate(env, untrained, env.train_tasks(), ref=untrained, seed=10_000, n=8)
    assert abs(rows[0]["train_pass"] - ref["pass_rate"]) < 1e-12


def test_pg_step_reports_the_batch_mean_reward_in_range():
    env = ToyEnv()
    pol = env.init_policy(seed=0)
    rng = np.random.default_rng(0)
    r = pg_step(env, pol, env.train_tasks()[:8], rng, 8, honest, 5.0)
    assert 0.0 <= r <= 1.0
