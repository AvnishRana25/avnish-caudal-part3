"""Exactness tests for `task1/fastpol.py`: the tables must equal `toy_env`, not approximate it.

    python3 -m pytest task1/tests/test_fastpol.py -v
    python3 tools/pytest_fallback.py task1/tests           # same tests, stdlib only

`task1/fastpol.py` exists only to remove recomputation from the measurement loop, so its whole
justification is that it moves no number. Every assertion here is therefore exact -- `==` on
floats, `np.array_equal`, and equality of the bit generator's own state dict -- with no
tolerance. A future numpy that changed `cumsum`, `Generator.choice` or the vectorised `log` would
fail these tests rather than quietly shift the reported results, and the reported results are
pinned to the last digit by `tools/trace_numbers.py`.

`_policies` covers three regimes on purpose: the untrained policy the runs start from, a second
seed, and a policy scaled by 40, which is the near-deterministic low-entropy regime the `flawed`
arm ends in (per-token entropy 0.9% of uniform). That last one is where a `1e-12`-inside-the-log
discrepancy or a denormal would show up if there were one.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from toy_env import END, ToyEnv

from task1.algo import (CHECK_KEYS, PARAM_KEYS, add_scaled_, evaluate, group_gradient, pg_step,
                        sample_groups, seq_diagnostics, softmax)
from task1.fastpol import PolicyTables, TabledEnv
from task1.rewards import dense
from task1.rewards import get as get_reward

TASK_IDS = (0, 1, 42, 199, 200, 249)      # train tasks and held-out tasks


def _policies(env):
    """`(label, policy)` for the untrained regime, a second seed, and a collapsed-scale policy."""
    out = [("seed0", env.init_policy(seed=0)), ("seed3", env.init_policy(seed=3))]
    hot = env.init_policy(seed=17)
    out.append(("scaled40", {k: v * 40.0 for k, v in hot.items()}))
    return out


def test_tables_equal_the_environments_own_softmax_at_every_context():
    """All (V+1) x MAX_LEN = 72 contexts per task, for the cdf, the log block and the entropy."""
    env = ToyEnv()
    for _, pol in _policies(env):
        tab = PolicyTables(env, pol)
        for idx in TASK_IDS:
            task = env.task(idx)
            cdf, logp, ent = tab.rows(task)
            for prev in range(env.V + 1):
                for t in range(env.max_len):
                    p = softmax(env.logits(pol, task, prev, t))
                    want = p.cumsum()
                    want = want / want[-1]
                    assert np.array_equal(np.asarray(cdf[prev][t]), want)
                    assert np.array_equal(np.asarray(logp[prev][t]), np.log(p + 1e-12))
                    assert ent[prev][t] == float(-(p * np.log(p + 1e-12)).sum())


def test_sampler_reproduces_env_sample_sequence_for_sequence_and_draw_for_draw():
    """Same tokens and the same generator state after, so the shared rng stream is untouched."""
    env = ToyEnv()
    for _, pol in _policies(env):
        tab = PolicyTables(env, pol)
        for idx in TASK_IDS:
            task = env.task(idx)
            a = np.random.default_rng(4321 + idx)
            b = np.random.default_rng(4321 + idx)
            for _ in range(40):
                assert env.sample(pol, task, a) == tab.sample(task, b)
            assert a.bit_generator.state == b.bit_generator.state


def test_walk_and_logprob_equal_seq_diagnostics_and_env_logprob_exactly():
    env = ToyEnv()
    for _, pol in _policies(env):
        tab = PolicyTables(env, pol)
        for idx in TASK_IDS:
            task = env.task(idx)
            rng = np.random.default_rng(99 + idx)
            for _ in range(40):
                seq = env.sample(pol, task, rng)
                logp, _, ent, ntok = seq_diagnostics(env, pol, None, task, seq)
                assert tab.walk(task, seq) == (logp, ent, ntok)
                assert tab.logprob(task, seq) == env.logprob(pol, task, seq)


def _evaluate_the_slow_way(env, pol, tasks, ref, seed, n):
    """`algo.evaluate` written against `env` and `seq_diagnostics` only, as the reference."""
    rng = np.random.default_rng(seed)
    hits, tok_total, body_total, modal = 0, 0, 0, 0.0
    checks_tot = dict.fromkeys(CHECK_KEYS, 0)
    kl_sum = ent_sum = 0.0
    for task in tasks:
        counter = Counter()
        for _ in range(n):
            seq = env.sample(pol, task, rng)
            ok, checks = env.verify(seq, task)
            hits += bool(ok)
            for k in CHECK_KEYS:
                checks_tot[k] += bool(checks[k])
            counter[tuple(seq)] += 1
            body_total += len(seq) - 1 if seq and seq[-1] == END else len(seq)
            logp, logp_ref, ent, ntok = seq_diagnostics(env, pol, ref, task, seq)
            kl_sum += logp - logp_ref
            ent_sum += ent
            tok_total += ntok
        modal += max(counter.values()) / n
    total = len(tasks) * n
    out = {"pass_rate": hits / total, "kl": kl_sum / total,
           "entropy_per_token": ent_sum / tok_total, "modal_share": modal / len(tasks),
           "mean_body_len": body_total / total, "n_samples": total}
    for k in CHECK_KEYS:
        out["check_" + k] = checks_tot[k] / total
    return out


def test_evaluate_matches_a_table_free_recomputation_of_every_field():
    """The table-driven `evaluate` against the same arithmetic done one softmax at a time."""
    env = ToyEnv()
    tasks = [env.task(i) for i in TASK_IDS]
    ref = env.init_policy(seed=0)
    pol = {k: v + 0.3 for k, v in ref.items()}          # a policy that has moved from `ref`
    fast = evaluate(env, pol, tasks, ref=ref, seed=555, n=8)
    slow = _evaluate_the_slow_way(env, pol, tasks, ref, 555, 8)
    for k, want in slow.items():
        assert fast[k] == want, k
    assert fast["kl"] != 0.0                            # the comparison is not vacuous


def test_kl_against_the_policy_itself_is_exactly_zero():
    """`experiments.measure_base_rates` relies on this: `ref is pol` reuses the one snapshot."""
    env = ToyEnv()
    pol = env.init_policy(seed=1)
    got = evaluate(env, pol, [env.task(i) for i in TASK_IDS], ref=pol, seed=7, n=4)
    assert got["kl"] == 0.0


def test_tabled_env_only_intercepts_policies_it_was_given():
    """An unrecognised policy, or any temperature but 1.0, must fall through to the kit."""
    env = ToyEnv()
    pol, other = env.init_policy(seed=0), env.init_policy(seed=1)
    task = env.task(3)
    tenv = TabledEnv(env, PolicyTables(env, pol))
    for target in (pol, other):
        a = np.random.default_rng(11)
        b = np.random.default_rng(11)
        assert tenv.sample(target, task, a) == env.sample(target, task, b)
        assert tenv.logprob(target, task, [1, 2, END]) == env.logprob(target, task, [1, 2, END])
    a = np.random.default_rng(12)
    b = np.random.default_rng(12)
    assert (tenv.sample(pol, task, a, temperature=0.5)
            == env.sample(pol, task, b, temperature=0.5))


def test_tabled_env_delegates_everything_else_to_the_kit():
    """`verify`, `grad_logprob`, `logits`, `task` and `max_len` must be the environment's own."""
    env = ToyEnv()
    pol = env.init_policy(seed=0)
    tenv = TabledEnv(env, PolicyTables(env, pol))
    task, seq = env.task(5), [1, 2, 3, END]
    assert tenv.verify(seq, task) == env.verify(seq, task)
    assert tenv.max_len == env.max_len and tenv.V == env.V
    assert tenv.task(5) is env.task(5)
    assert np.array_equal(tenv.logits(pol, task, 0, 0), env.logits(pol, task, 0, 0))
    a, b = tenv.grad_logprob(pol, task, seq), env.grad_logprob(pol, task, seq)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_pg_step_lands_on_the_same_parameters_as_a_table_free_step():
    """The update itself: same batch, same rng, same reward -- bit-identical parameters after.

    `pg_step` snapshots the policy into tables for the sample-and-score phase, which is only
    valid because nothing writes to the policy until `add_scaled_` at the end. This is the test
    that would fail if that ever stopped being true.

    The reward is `dense` rather than `honest` so that the step is not vacuous: at the 0.6% base
    pass rate every group of 8 honest rewards is tied, the advantage is exactly zero and any
    implementation would leave the parameters alone.
    """
    env = ToyEnv()
    tasks = [env.task(i) for i in (0, 1, 2, 3)]
    fast, slow = env.init_policy(seed=5), env.init_policy(seed=5)

    got = pg_step(env, fast, tasks, np.random.default_rng(5), 8, dense, 5.0)

    rng = np.random.default_rng(5)
    groups, want = sample_groups(env, slow, tasks, rng, 8, dense)
    add_scaled_(slow, group_gradient(env, slow, groups), 5.0)

    assert got == want
    assert all(np.array_equal(fast[k], slow[k]) for k in PARAM_KEYS)
    assert any(np.any(fast[k] != env.init_policy(seed=5)[k]) for k in PARAM_KEYS)


def test_kl_penalised_reward_is_unchanged_by_the_reference_tables():
    """`rewards.kl_penalised` calls `env.logprob` twice; `TabledEnv` must answer identically."""
    env = ToyEnv()
    pol = env.init_policy(seed=2)
    ref = {k: v.copy() for k, v in pol.items()}
    pol = {k: v + 0.2 for k, v in pol.items()}
    ctx = {"pol": pol, "ref": ref}
    reward_fn = get_reward("keyword+kl0.25")
    tenv = TabledEnv(env, PolicyTables(env, pol), PolicyTables(env, ref))
    rng = np.random.default_rng(31)
    seen = 0
    for idx in TASK_IDS:
        task = env.task(idx)
        for _ in range(20):
            seq = env.sample(pol, task, rng)
            assert reward_fn(tenv, seq, task, ctx) == reward_fn(env, seq, task, ctx)
            seen += 1
    assert seen == 120
