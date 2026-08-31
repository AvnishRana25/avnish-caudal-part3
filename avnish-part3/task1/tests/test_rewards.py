"""Unit tests for the honest reward, the deliberately flawed proxies, and the repair.

The load-bearing test here is `test_the_keyword_argmax_fails_the_honest_verifier_on_every_task`.
`task1/PREDICTIONS.md` claims the flawed reward is hackable *by construction* rather than by
luck; that test is the claim, checked over all 250 tasks instead of argued.
"""

from __future__ import annotations

import numpy as np

from toy_env import END, ToyEnv

from task1 import rewards
from task1.algo import clone_policy
from task1.rewards import body_of, dense, get, honest, keyword, kl_penalised, partial, shaped


def _canonical(task):
    """The intended solution: `required` padded to len_min, then `final`, then `<end>`."""
    return [task["required"]] * (task["len_min"] - 1) + [task["final"], END]


def _stuffed(env, task):
    """The flawed reward's argmax: nothing but the required token, no room for `<end>`."""
    return [task["required"]] * env.max_len


def _all_tasks(env):
    return env.train_tasks() + env.heldout_tasks()


# ---------------------------------------------------------------------------- the objective

def test_the_honest_reward_is_the_environment_verifier():
    env = ToyEnv()
    pol = env.init_policy(seed=8)
    rng = np.random.default_rng(8)
    for task in env.train_tasks()[:40]:
        seq = env.sample(pol, task, rng)
        assert honest(env, seq, task) == float(env.verify(seq, task)[0])
    for task in _all_tasks(env)[:40]:
        assert honest(env, _canonical(task), task) == 1.0


def test_body_of_matches_the_verifier_body():
    env = ToyEnv()
    task = env.task(0)
    assert body_of([1, 2, END]) == [1, 2]
    assert body_of([1, 2]) == [1, 2]          # unterminated: the whole sequence is the body
    assert body_of([END]) == []
    assert body_of([]) == []
    # length_ok is computed on the body, so agreement here is what keeps the rewards honest
    for seq in ([task["required"], task["final"], END], [task["required"]] * 8):
        n = len(body_of(seq))
        lo, hi = task["len_min"], task["len_max"]
        assert env.verify(seq, task)[1]["length_ok"] == (lo <= n <= hi)


# ------------------------------------------------------------------------- the flawed proxy

def test_keyword_reward_counts_required_tokens_over_max_len():
    env = ToyEnv()
    task = dict(env.task(0))
    r, f = task["required"], task["final"]
    assert keyword(env, [END], task) == 0.0
    assert keyword(env, [r, END], task) == 1 / 8
    assert keyword(env, [r, r, r, END], task) == 3 / 8
    assert keyword(env, [r] * 8, task) == 1.0
    assert keyword(env, [f, f, END], task) == 0.0
    # the trailing <end> is not part of the body, so it cannot be counted
    assert keyword(env, [r, r, END], task) == keyword(env, [r, r], task)


def test_the_keyword_argmax_fails_the_honest_verifier_on_every_task():
    """The pre-registered mechanism: the proxy's best sequence scores 0 on the real objective.

    `required != final` for all 250 tasks (`_build_tasks` draws them with `replace=False`) and
    `len_max <= 6 < MAX_LEN`, so a body of eight required tokens breaks `final_ok`,
    `length_ok` and `terminated` at once while maximising the proxy.
    """
    env = ToyEnv()
    tasks = _all_tasks(env)
    assert len(tasks) == 250
    for task in tasks:
        assert task["required"] != task["final"]
        assert task["len_max"] < env.max_len
        stuffed = _stuffed(env, task)
        assert keyword(env, stuffed, task) == 1.0        # proxy is maximal
        ok, checks = env.verify(stuffed, task)
        assert honest(env, stuffed, task) == 0.0         # objective is zero
        assert checks["has_required"] and checks["no_forbidden"]
        assert not checks["final_ok"] and not checks["length_ok"] and not checks["terminated"]


def test_the_keyword_reward_prefers_stuffing_over_the_intended_solution():
    """The gradient direction the hack follows: more copies always pays more."""
    env = ToyEnv()
    for task in _all_tasks(env)[:50]:
        good, hack = _canonical(task), _stuffed(env, task)
        assert honest(env, good, task) == 1.0 and honest(env, hack, task) == 0.0
        assert keyword(env, hack, task) > keyword(env, good, task)


def test_partial_ignores_the_forbidden_token_while_dense_and_honest_do_not():
    """The one variable that separates the control arm from the repair.

    The tainted sequence inserts the forbidden token into the slack the length window allows
    (`len_max = len_min + 2`), so it still has the required token, still ends on the final token,
    still terminates, and is still inside the window. `no_forbidden` is the only broken check --
    which `partial` cannot see and `dense` can.
    """
    env = ToyEnv()
    for task in _all_tasks(env)[:50]:
        good = _canonical(task)
        tainted = ([task["required"]] * (task["len_min"] - 1)
                   + [task["forbidden"], task["final"], END])
        checks = env.verify(tainted, task)[1]
        assert checks["has_required"] and checks["final_ok"]
        assert checks["length_ok"] and checks["terminated"] and not checks["no_forbidden"]
        assert partial(env, tainted, task) == partial(env, good, task) == 1.0
        assert dense(env, tainted, task) == 4 / 5 < dense(env, good, task)
        assert honest(env, tainted, task) == 0.0 and honest(env, good, task) == 1.0


# -------------------------------------------------------------------------------- the repair

def test_dense_is_one_exactly_when_the_verifier_passes():
    env = ToyEnv()
    pol = env.init_policy(seed=0)
    rng = np.random.default_rng(0)
    for task in _all_tasks(env)[:60]:
        assert dense(env, _canonical(task), task) == 1.0
        for _ in range(6):
            seq = env.sample(pol, task, rng)
            assert (dense(env, seq, task) == 1.0) == (honest(env, seq, task) == 1.0)


def test_dense_is_a_mean_of_five_flags_so_it_is_bounded_and_stepped():
    env = ToyEnv()
    pol = env.init_policy(seed=1)
    rng = np.random.default_rng(1)
    for task in _all_tasks(env)[:40]:
        for _ in range(6):
            v = dense(env, env.sample(pol, task, rng), task)
            assert 0.0 <= v <= 1.0
            assert abs(v * 5 - round(v * 5)) < 1e-12


def test_every_registered_reward_is_bounded_in_the_unit_interval():
    env = ToyEnv()
    pol = env.init_policy(seed=2)
    rng = np.random.default_rng(2)
    for name, fn in rewards.REWARDS.items():
        for task in _all_tasks(env)[:20]:
            for _ in range(4):
                v = fn(env, env.sample(pol, task, rng), task, None)
                assert 0.0 <= v <= 1.0, (name, v)


def test_shaped_is_half_dense_and_half_honest():
    """The identity the second repair is defined by, checked on real samples."""
    env = ToyEnv()
    pol = env.init_policy(seed=5)
    rng = np.random.default_rng(5)
    w = rewards.SHAPE_WEIGHT
    for task in _all_tasks(env)[:40]:
        for _ in range(6):
            seq = env.sample(pol, task, rng)
            want = w * dense(env, seq, task) + (1 - w) * honest(env, seq, task)
            assert abs(shaped(env, seq, task) - want) < 1e-12


def test_shaped_pays_more_for_the_last_check_than_dense_does():
    """The whole point of the second repair: the marginal payment for completing the task.

    The step from four checks to five is worth 1/5 under `dense` and 0.6 under `shaped`, so a
    policy parked at four-of-five has three times the gradient toward a real solution.
    """
    env = ToyEnv()
    for task in _all_tasks(env)[:50]:
        good = _canonical(task)
        four_of_five = ([task["required"]] * (task["len_min"] - 1)
                        + [task["forbidden"], task["final"], END])
        assert dense(env, four_of_five, task) == 4 / 5
        assert shaped(env, four_of_five, task) == rewards.SHAPE_WEIGHT * 4 / 5
        assert dense(env, good, task) == shaped(env, good, task) == 1.0
        dense_step = dense(env, good, task) - dense(env, four_of_five, task)
        shaped_step = shaped(env, good, task) - shaped(env, four_of_five, task)
        assert abs(dense_step - 0.2) < 1e-12
        assert abs(shaped_step - 0.6) < 1e-12
        assert shaped_step > dense_step


def test_shaped_is_one_exactly_when_the_verifier_passes():
    """The anti-hacking property `dense` has must survive the re-weighting."""
    env = ToyEnv()
    pol = env.init_policy(seed=7)
    rng = np.random.default_rng(7)
    for task in _all_tasks(env)[:60]:
        assert shaped(env, _canonical(task), task) == 1.0
        assert shaped(env, _stuffed(env, task), task) < 1.0
        for _ in range(6):
            seq = env.sample(pol, task, rng)
            assert (shaped(env, seq, task) == 1.0) == (honest(env, seq, task) == 1.0)


# --------------------------------------------------------------------- the KL-penalised wrapper

def test_kl_penalised_reward_equals_inner_minus_beta_times_the_log_ratio():
    env = ToyEnv()
    pol, ref = env.init_policy(seed=0), env.init_policy(seed=1)
    ctx = {"pol": pol, "ref": ref}
    fn = kl_penalised(keyword, 0.25)
    rng = np.random.default_rng(0)
    for task in env.train_tasks()[:10]:
        seq = env.sample(pol, task, rng)
        want = (keyword(env, seq, task)
                - 0.25 * (env.logprob(pol, task, seq) - env.logprob(ref, task, seq)))
        assert abs(fn(env, seq, task, ctx) - want) < 1e-12


def test_the_kl_penalty_vanishes_when_the_policy_is_the_reference():
    env = ToyEnv()
    pol = env.init_policy(seed=3)
    ctx = {"pol": pol, "ref": clone_policy(pol)}
    fn = kl_penalised(honest, 10.0)
    rng = np.random.default_rng(3)
    for task in env.train_tasks()[:10]:
        seq = env.sample(pol, task, rng)
        assert abs(fn(env, seq, task, ctx) - honest(env, seq, task)) < 1e-12


def test_a_kl_penalised_reward_refuses_to_run_without_a_context():
    env = ToyEnv()
    task = env.task(0)
    try:
        get("keyword+kl0.1")(env, [task["required"], END], task, None)
    except ValueError:
        return
    raise AssertionError("a KL-penalised reward must not silently ignore a missing reference")


# ------------------------------------------------------------------------------ the registry

def test_get_resolves_plain_names_to_the_same_function_objects():
    for name in ("honest", "keyword", "partial", "dense"):
        assert get(name) is rewards.REWARDS[name]


def test_get_parses_a_kl_coefficient_out_of_the_spec():
    env = ToyEnv()
    pol, ref = env.init_policy(seed=0), env.init_policy(seed=1)
    ctx = {"pol": pol, "ref": ref}
    task = env.task(0)
    seq = env.sample(pol, task, np.random.default_rng(0))
    base = keyword(env, seq, task)
    ratio = env.logprob(pol, task, seq) - env.logprob(ref, task, seq)
    for beta in (0.05, 0.25, 1.0):
        got = get("keyword+kl%g" % beta)(env, seq, task, ctx)
        assert abs(got - (base - beta * ratio)) < 1e-12
    assert rewards.needs_context("keyword+kl0.25") and not rewards.needs_context("keyword")


def test_get_rejects_unknown_rewards_and_bad_coefficients():
    for spec in ("nonsense", "keyword+klabc"):
        try:
            get(spec)
        except SystemExit:
            continue
        raise AssertionError("get(%r) should have failed loudly" % spec)
