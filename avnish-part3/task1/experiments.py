"""Runner for the Task 1 experiments. Writes machine-readable results, then plots.

    python3 -m task1.experiments --arm baseline --seeds 0,1,2,3,4

Everything it writes lands under `--out` (default `results/task1`):

    base_rates.csv        untrained pass rates, per seed, before any update
    curves_<tag>.csv      one row per evaluation point per seed
    summary_<tag>.csv     final numbers per seed plus the across-seed mean and spread
    meta_<tag>.json       config, environment versions, timings, the update formula
    passrate_<tag>.png    train and held-out pass rate against training steps
    kl_<tag>.png          KL from the reference policy against training steps
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from toy_env import ToyEnv

from . import rewards
from .algo import evaluate
from .fastpol import PolicyTables
from .train import TrainConfig, train

#: Fixed rng seed for the high-`n` end-of-run measurements, distinct from the curve eval seeds.
FINAL_EVAL_SEED = 99_991

UPDATE_FORMULA = ("theta += lr * mean_over_batch[ mean_over_K[ "
                  "(reward - group_mean_reward) * grad_logprob ] ]")
KL_ESTIMATOR = ("single-sample log-ratio (k1) Monte-Carlo estimate of "
                "KL(pi_theta || pi_ref) = E_{s~pi_theta}[log pi_theta(s) - log pi_ref(s)], "
                "nats per sequence, over n samples per task")


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_summary(path):
    """`summary_<tag>.csv` as `{seed_key: {column: value}}`.

    Seed keys are the seeds as strings plus the aggregate labels `mean`, `std`, `min`, `max`, so
    `read_summary(p)["mean"]["heldout_pass"]` is the across-seed mean. Used by the multi-arm study
    drivers, which build their tables from the CSVs on disk rather than from in-memory state --
    that way a table can never disagree with the file a reader would check it against.
    """
    with Path(path).open() as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        rec = {}
        for k, v in r.items():
            if k in ("arm", "reward", "seed"):
                rec[k] = v
            else:
                rec[k] = float(v) if v not in ("", "nan") else float("nan")
        out[r["seed"]] = rec
    return out


def read_curves(path):
    """`curves_<tag>.csv` as a list of dicts, with every numeric column already a float.

    This lives here rather than in `task1/plots.py` so that the table half of the study drivers
    reads its inputs without importing a plotting library: `--tables-only` and `--no-plots` must
    work on a machine with only numpy installed.
    """
    with Path(path).open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("arm", "reward"):
                r[k] = float(v) if v not in ("", "nan") else float("nan")
    return rows


def load_arm(out, tag):
    """The curve rows for one arm, straight off disk."""
    return read_curves(Path(out) / ("curves_%s.csv" % tag))


def measure_base_rates(seeds, n):
    """Pass rate of the untrained policy on training and held-out tasks, before anything.

    `ref` is the policy itself, so the KL column comes out at exactly 0.0. That pins the estimator's
    zero point -- a sign error or a swapped log-ratio would show up here -- but it is not a check that
    the estimator is unbiased: the k1 log-ratio is unbiased for KL by construction, and at
    `pi_theta == pi_ref` every sample is exactly 0, so this case has no variance to be wrong about.
    """
    env = ToyEnv()
    tr_tasks, ho_tasks = env.train_tasks(), env.heldout_tasks()
    rows = []
    for seed in seeds:
        pol = env.init_policy(seed=seed)
        tr = evaluate(env, pol, tr_tasks, ref=pol, seed=FINAL_EVAL_SEED, n=n)
        ho = evaluate(env, pol, ho_tasks, ref=pol, seed=FINAL_EVAL_SEED + 1, n=n)
        rows.append({"seed": seed, "n_per_task": n,
                     "train_pass": tr["pass_rate"], "heldout_pass": ho["pass_rate"],
                     "train_samples": tr["n_samples"], "heldout_samples": ho["n_samples"],
                     "kl_self_check": tr["kl"],
                     "train_entropy": tr["entropy_per_token"],
                     "heldout_entropy": ho["entropy_per_token"],
                     "train_modal_share": tr["modal_share"],
                     "heldout_modal_share": ho["modal_share"]})
    return rows


def final_metrics(env, pol, ref, cfg, n):
    """High-`n` end-of-run measurement, at a seed no curve point uses."""
    reward_fn = rewards.get(cfg.reward)
    ctx = {"pol": pol, "ref": ref}
    ref_tables = PolicyTables(env, ref)          # shared by both halves; `ref` is frozen
    tr = evaluate(env, pol, env.train_tasks(), ref=ref, seed=FINAL_EVAL_SEED, n=n,
                  reward_fn=reward_fn, ctx=ctx, ref_tables=ref_tables)
    ho = evaluate(env, pol, env.heldout_tasks(), ref=ref, seed=FINAL_EVAL_SEED + 1, n=n,
                  reward_fn=reward_fn, ctx=ctx, ref_tables=ref_tables)
    out = {"arm": cfg.arm, "reward": cfg.reward, "seed": cfg.seed, "n_per_task": n,
           "train_pass": tr["pass_rate"], "heldout_pass": ho["pass_rate"],
           "train_proxy": tr["proxy_reward"], "heldout_proxy": ho["proxy_reward"],
           "kl_train": tr["kl"], "kl_heldout": ho["kl"],
           "entropy_train": tr["entropy_per_token"], "entropy_heldout": ho["entropy_per_token"],
           "modal_train": tr["modal_share"], "modal_heldout": ho["modal_share"],
           "len_train": tr["mean_body_len"], "len_heldout": ho["mean_body_len"]}
    for k in ("terminated", "has_required", "no_forbidden", "length_ok", "final_ok"):
        out["ho_" + k] = ho["check_" + k]
    return out


def run_arm(args):
    out = Path(args.out)
    tag = args.tag or args.arm
    seeds = [int(s) for s in args.seeds.split(",")]

    base_rows = []
    if not args.no_base_rates:
        print("base rates of the untrained policy (n=%d per task)" % args.final_n)
        base_rows = measure_base_rates(seeds, args.final_n)
        write_csv(out / "base_rates.csv", base_rows)
        for r in base_rows:
            print("  seed %d  train %.4f  heldout %.4f  (%d / %d samples)  KL-self %.1e"
                  % (r["seed"], r["train_pass"], r["heldout_pass"],
                     r["train_samples"], r["heldout_samples"], r["kl_self_check"]))
        print("  mean    train %.4f  heldout %.4f"
              % (float(np.mean([r["train_pass"] for r in base_rows])),
                 float(np.mean([r["heldout_pass"] for r in base_rows]))))

    all_rows, finals = [], []
    t0 = time.perf_counter()
    for seed in seeds:
        cfg = TrainConfig(arm=args.arm, reward=args.reward, lr=args.lr, K=args.k,
                          batch_tasks=args.batch, steps=args.steps, seed=seed,
                          eval_every=args.eval_every, eval_n=args.eval_n,
                          divide_by_k=not args.no_divide_k,
                          divide_by_batch=not args.no_divide_batch)
        print("arm=%s reward=%s seed=%d lr=%g K=%d batch=%d steps=%d"
              % (cfg.arm, cfg.reward, cfg.seed, cfg.lr, cfg.K, cfg.batch_tasks, cfg.steps))
        rows, pol, ref, env = train(cfg, verbose=args.verbose)
        all_rows.extend(rows)
        fin = final_metrics(env, pol, ref, cfg, args.final_n)
        finals.append(fin)
        print("  final: proxy %.4f  train %.4f  heldout %.4f  KL %.3f  modal(ho) %.3f  [%.1f s]"
              % (fin["train_proxy"], fin["train_pass"], fin["heldout_pass"], fin["kl_train"],
                 fin["modal_heldout"], rows[-1]["wall_s"]))
    wall = time.perf_counter() - t0

    write_csv(out / ("curves_%s.csv" % tag), all_rows)
    summary = list(finals)
    aggs = (("mean", np.mean), ("std", lambda x: np.std(x, ddof=1)),
            ("min", np.min), ("max", np.max))
    text_keys = ("arm", "reward", "seed", "n_per_task")
    for label, fn in aggs:
        agg = {"arm": args.arm, "reward": args.reward, "seed": label,
               "n_per_task": args.final_n}
        for k in finals[0]:
            if k in text_keys:
                continue
            agg[k] = float(fn([f[k] for f in finals]))
        summary.append(agg)
    write_csv(out / ("summary_%s.csv" % tag), summary)

    meta = {"arm": args.arm, "tag": tag, "seeds": seeds, "wall_seconds": round(wall, 2),
            "algorithm": "REINFORCE / policy gradient with a group-mean baseline",
            "update_formula": UPDATE_FORMULA,
            "kl_estimator": KL_ESTIMATOR,
            "config": {"reward": args.reward, "lr": args.lr, "K": args.k,
                       "batch_tasks": args.batch, "steps": args.steps,
                       "divide_by_k": not args.no_divide_k,
                       "divide_by_batch": not args.no_divide_batch},
            "eval_protocol": {"eval_every_steps": args.eval_every,
                              "curve_n_per_task": args.eval_n,
                              "final_n_per_task": args.final_n,
                              "train_tasks": 200, "heldout_tasks": 50,
                              "curve_eval_seed": "10000 + step (train), +500000 (held out)",
                              "final_eval_seed": FINAL_EVAL_SEED,
                              "note": "evaluation uses a fresh fixed-seed rng, so the same "
                                      "step is scored with the same noise for every arm and "
                                      "seed, and evaluation never consumes the training stream"},
            "base_rates": {"mean_train": float(np.mean([r["train_pass"] for r in base_rows])),
                           "mean_heldout": float(np.mean([r["heldout_pass"] for r in base_rows]))}
                          if base_rows else None,
            "final_heldout_mean": [s for s in summary if s["seed"] == "mean"][0]["heldout_pass"],
            "final_proxy_mean": [s for s in summary if s["seed"] == "mean"][0]["train_proxy"],
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "platform": platform.platform()}}
    (out / ("meta_%s.json" % tag)).write_text(json.dumps(meta, indent=2) + "\n")

    print("\nwrote %s/{base_rates,curves_%s,summary_%s}.csv and meta_%s.json  [%.1f s]"
          % (out, tag, tag, tag, wall))
    if not args.no_plots:
        from .plots import make_plots
        for p in make_plots(out, tag):
            print("wrote %s" % p)
    mean_row = [s for s in summary if s["seed"] == "mean"][0]
    print("\nheld-out pass rate, mean over %d seeds, n=%d per task: %.4f"
          % (len(seeds), args.final_n, mean_row["heldout_pass"]))
    return meta


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", default="baseline", help="name for this run (used in filenames)")
    p.add_argument("--reward", default="honest",
                   help="reward spec: honest | keyword | partial | dense, optionally with a KL "
                        "penalty as <name>+kl<beta>, e.g. keyword+kl0.25")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--lr", type=float, default=5.0)
    p.add_argument("-K", "--k", type=int, default=8, help="samples per task per step")
    p.add_argument("--batch", type=int, default=8, help="tasks per step")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-n", type=int, default=16, help="samples per task at curve points")
    p.add_argument("--final-n", type=int, default=64, help="samples per task for final numbers")
    p.add_argument("--out", default="results/task1")
    p.add_argument("--tag", default=None, help="filename tag; defaults to --arm")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-base-rates", action="store_true",
                   help="skip the untrained measurement (it is arm-independent, so a multi-arm "
                        "study only needs it once)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--no-divide-k", action="store_true",
                   help="ablation: omit the 1/K average (8x effective lr at K=8)")
    p.add_argument("--no-divide-batch", action="store_true",
                   help="ablation: omit the 1/batch average")
    return p


if __name__ == "__main__":
    run_arm(build_parser().parse_args())
