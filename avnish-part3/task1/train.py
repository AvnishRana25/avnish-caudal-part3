"""The Task 1 training loop: REINFORCE with a group-mean baseline on `toy_env`.

Held-out tasks (env indices 200-249) are never sampled into a batch. `sample_batch` is the only
place batches are drawn, and it draws from `range(N_TRAIN)` only, which
`tests/test_algo.py::test_training_batches_never_touch_heldout_tasks` checks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, asdict

import numpy as np

from toy_env import N_TRAIN, ToyEnv

from . import rewards
from .algo import CHECK_KEYS, clone_policy, evaluate, pg_step
from .fastpol import PolicyTables

#: Evaluation rng seeds live here, well away from the training seeds (0..4), so that evaluation
#: never consumes randomness from the training stream and vice versa.
EVAL_SEED_BASE = 10_000
HELDOUT_SEED_OFFSET = 500_000


@dataclass(frozen=True)
class TrainConfig:
    arm: str = "baseline"
    reward: str = "honest"
    lr: float = 5.0
    K: int = 8
    batch_tasks: int = 8
    steps: int = 600
    seed: int = 0
    eval_every: int = 25
    eval_n: int = 16
    divide_by_k: bool = True
    divide_by_batch: bool = True

    def as_dict(self):
        return asdict(self)


def sample_batch(rng, train_tasks, batch_tasks):
    """Draw `batch_tasks` distinct training tasks. The only batch source in the pipeline."""
    idx = rng.choice(N_TRAIN, size=batch_tasks, replace=False)
    return [train_tasks[int(i)] for i in idx]


def _row(cfg, step, wall, batch_reward, tr, ho):
    row = {"arm": cfg.arm, "reward": cfg.reward, "seed": cfg.seed, "step": step,
           "train_pass": tr["pass_rate"], "heldout_pass": ho["pass_rate"],
           "train_proxy": tr["proxy_reward"], "heldout_proxy": ho["proxy_reward"],
           "kl_train": tr["kl"], "kl_heldout": ho["kl"],
           "entropy_train": tr["entropy_per_token"], "entropy_heldout": ho["entropy_per_token"],
           "modal_train": tr["modal_share"], "modal_heldout": ho["modal_share"],
           "len_train": tr["mean_body_len"], "len_heldout": ho["mean_body_len"],
           "batch_reward": batch_reward, "wall_s": wall}
    for k in CHECK_KEYS:
        row["tr_" + k] = tr["check_" + k]
        row["ho_" + k] = ho["check_" + k]
    return row


def train(cfg: TrainConfig, *, verbose=False):
    """Run one training arm. Returns `(rows, policy, ref_policy, env)`.

    `rows[0]` is the untrained policy measured before any update, so every later number in the
    run shares that denominator. Every row carries both the reward actually being optimised
    (`train_proxy` / `heldout_proxy`, measured on the evaluation samples) and the honest pass
    rate from `env.verify` on those same samples, which is what makes reward hacking visible.
    """
    env = ToyEnv()
    train_tasks, heldout_tasks = env.train_tasks(), env.heldout_tasks()
    pol = env.init_policy(seed=cfg.seed)
    ref = clone_policy(pol)                      # frozen copy of the starting policy
    rng = np.random.default_rng(cfg.seed)        # training stream only
    reward_fn = rewards.get(cfg.reward)
    ctx = {"pol": pol, "ref": ref}               # `pol` mutates in place, so this stays current
    # `ref` is never written to again, so its 72 per-context rows per task are the same at every
    # checkpoint and on every KL-penalised reward call: build them once for the whole run.
    ref_tables = PolicyTables(env, ref)
    t0 = time.perf_counter()

    def record(step, batch_reward):
        s = EVAL_SEED_BASE + step
        tr = evaluate(env, pol, train_tasks, ref=ref, seed=s, n=cfg.eval_n,
                      reward_fn=reward_fn, ctx=ctx, ref_tables=ref_tables)
        ho = evaluate(env, pol, heldout_tasks, ref=ref, seed=s + HELDOUT_SEED_OFFSET,
                      n=cfg.eval_n, reward_fn=reward_fn, ctx=ctx, ref_tables=ref_tables)
        row = _row(cfg, step, time.perf_counter() - t0, batch_reward, tr, ho)
        rows.append(row)
        if verbose:
            print("  step %4d  proxy %6.3f  train %.3f  heldout %.3f  KL %7.3f"
                  % (step, row["train_proxy"], row["train_pass"], row["heldout_pass"],
                     row["kl_train"]))
        return row

    rows = []
    record(0, float("nan"))
    window = []
    for step in range(1, cfg.steps + 1):
        batch = sample_batch(rng, train_tasks, cfg.batch_tasks)
        window.append(pg_step(env, pol, batch, rng, cfg.K, reward_fn, cfg.lr, ctx,
                              ref_tables=ref_tables,
                              divide_by_k=cfg.divide_by_k,
                              divide_by_batch=cfg.divide_by_batch))
        if step % cfg.eval_every == 0 or step == cfg.steps:
            record(step, float(np.mean(window)))
            window = []
    return rows, pol, ref, env
