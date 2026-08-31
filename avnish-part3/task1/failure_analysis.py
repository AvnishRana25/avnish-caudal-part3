"""Controlled failure analysis: the two configuration mistakes that actually happened here.

    python3 -m task1.failure_analysis --seeds 0,1,2       # ~36 s
    python3 -m task1.failure_analysis --tables-only

Every arm in this study uses `reward=honest`, so the reward is held fixed and the only thing
varying is the optimiser configuration. Two sub-studies, both matched on seeds and evaluation
seeds:

  A. learning rate            lr in {0.01, 0.1, 1, 5, 20}, correct normalization throughout.
     The trap: 0.01 and 0.1 are the values a person carries over from deep learning by habit, and
     at this scale they leave the pass rate sitting on the base rate for all 600 steps -- which is
     *observationally identical* to a gradient that is silently zero or wrong. That
     indistinguishability is the finding; the resolution is that correctness has to be established
     analytically (the finite-difference test in `task1/tests/test_algo.py`) rather than inferred
     from a learning curve.

  B. normalization            lr=5 with the 1/K average dropped (effective lr x K = x8), and with
     both the 1/K and 1/batch averages dropped (x K x B = x64).
     What actually happened: the first version of `group_gradient` divided the *shared* batch
     accumulator by K inside the loop over tasks, so every earlier task's contribution was
     re-divided by K once more for each remaining task -- a silent, compounding normalization
     error, with every printed hyperparameter still reading lr=5. It was caught by the
     finite-difference test in `task1/tests/test_algo.py`, which compares the gradient against the
     exact surrogate the assignment's formula implies rather than spot-checking the code, and it
     was fixed with a per-group accumulator: divide the group by K, add it into the batch
     accumulator, divide that by the batch size once at the end. The `divide_by_k` and
     `divide_by_batch` switches were added at the same time so the two averages could be pinned to
     exact factors of K and of the batch size by test. This sub-study turns those switches on
     deliberately, to put an outcome cost on a missing average rather than only a unit test.

Writes:

    failure_analysis.csv        one row per arm per seed plus mean/std, with the effective lr
    failure_lr_sweep.png        held-out pass rate and KL against step, per learning rate
    failure_normalization.png   the same two panels for the normalization ablation
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .experiments import build_parser, load_arm, read_summary, run_arm, write_csv


@dataclass(frozen=True)
class Config:
    tag: str
    lr: float
    divide_by_k: bool = True
    divide_by_batch: bool = True
    study: str = "lr"       # which sub-study this arm belongs to
    label: str = ""

    @property
    def multiplier(self):
        """How much the missing averages inflate the intended step size, at K=8 and batch=8."""
        return (1 if self.divide_by_k else 8) * (1 if self.divide_by_batch else 8)

    @property
    def effective_lr(self):
        return self.lr * self.multiplier


CONFIGS = [
    Config("fa_lr0p01", 0.01, study="lr", label="lr = 0.01  (conventional deep-learning value)"),
    Config("fa_lr0p1", 0.1, study="lr", label="lr = 0.1  (conventional deep-learning value)"),
    Config("fa_lr1", 1.0, study="lr", label="lr = 1"),
    Config("fa_lr5", 5.0, study="lr", label="lr = 5  (the assignment's value)"),
    Config("fa_lr20", 20.0, study="lr", label="lr = 20"),
    Config("fa_nodivk", 5.0, divide_by_k=False, study="norm",
           label="lr = 5, no 1/K average  (effective lr 40)"),
    Config("fa_nodivboth", 5.0, divide_by_k=False, divide_by_batch=False, study="norm",
           label="lr = 5, no 1/K and no 1/batch  (effective lr 320)"),
]

BY_TAG = {c.tag: c for c in CONFIGS}

#: The correctly-normalized lr=5 arm appears in both sub-studies, as the reference line.
REFERENCE_TAG = "fa_lr5"


def run_study(args):
    wanted = [BY_TAG[t] for t in args.only.split(",")] if args.only else list(CONFIGS)
    for i, cfg in enumerate(wanted):
        argv = ["--arm", cfg.tag, "--reward", "honest", "--seeds", args.seeds,
                "--lr", str(cfg.lr), "-K", str(args.k), "--batch", str(args.batch),
                "--steps", str(args.steps), "--out", args.out, "--no-base-rates", "--no-plots",
                "--eval-every", str(args.eval_every), "--eval-n", str(args.eval_n),
                "--final-n", str(args.final_n)]
        if not cfg.divide_by_k:
            argv.append("--no-divide-k")
        if not cfg.divide_by_batch:
            argv.append("--no-divide-batch")
        print("\n" + "=" * 78)
        print("ARM %d/%d  %s   lr=%g  divide_by_k=%s  divide_by_batch=%s  -> effective lr %g"
              % (i + 1, len(wanted), cfg.tag, cfg.lr, cfg.divide_by_k, cfg.divide_by_batch,
                 cfg.effective_lr))
        print("=" * 78)
        run_arm(build_parser().parse_args(argv))


def table(out, configs, base_heldout):
    rows_out = []
    for cfg in configs:
        summary = read_summary(Path(out) / ("summary_%s.csv" % cfg.tag))
        curves = load_arm(out, cfg.tag)
        end = max(int(r["step"]) for r in curves)
        for key in sorted(summary, key=lambda k: (not k.isdigit(), k)):
            if key in ("min", "max"):
                continue
            s = summary[key]
            # "flat at base" is the observable signature of the low-lr trap: the honest pass rate
            # never rises meaningfully above the untrained rate, and KL stays near zero.
            flat = (key != "std"
                    and s["heldout_pass"] < base_heldout + 0.02 and s["kl_train"] < 0.5)
            rows_out.append({"arm": cfg.tag, "study": cfg.study, "lr": cfg.lr,
                             "divide_by_k": cfg.divide_by_k,
                             "divide_by_batch": cfg.divide_by_batch,
                             "lr_multiplier": cfg.multiplier,
                             "effective_lr": cfg.effective_lr,
                             "seed": key, "steps": end,
                             "train_pass": s["train_pass"], "heldout_pass": s["heldout_pass"],
                             "kl_train": s["kl_train"],
                             "entropy_heldout": s["entropy_heldout"],
                             "modal_heldout": s["modal_heldout"],
                             "bodylen_heldout": s["len_heldout"],
                             "ho_terminated": s["ho_terminated"],
                             "ho_has_required": s["ho_has_required"],
                             "ho_no_forbidden": s["ho_no_forbidden"],
                             "ho_length_ok": s["ho_length_ok"],
                             "ho_final_ok": s["ho_final_ok"],
                             "indistinguishable_from_no_learning": bool(flat)})
    write_csv(Path(out) / "failure_analysis.csv", rows_out)
    return rows_out


def print_table(rows, base_heldout):
    print("\nfailure analysis: reward=honest for every arm, so only the optimiser config varies")
    print("untrained held-out base rate = %.4f\n" % base_heldout)
    print("%-14s %6s %6s %6s %10s %11s %13s %8s %9s  %s"
          % ("arm", "lr", "1/K", "1/B", "eff. lr", "train pass", "held-out pass", "KL",
             "ent/tok", "flat at base?"))
    print("-" * 116)
    for r in rows:
        if r["seed"] != "mean":
            continue
        print("%-14s %6g %6s %6s %10g %11.4f %13.4f %8.3f %9.4f  %s"
              % (r["arm"], r["lr"], "yes" if r["divide_by_k"] else "NO",
                 "yes" if r["divide_by_batch"] else "NO", r["effective_lr"],
                 r["train_pass"], r["heldout_pass"], r["kl_train"], r["entropy_heldout"],
                 "YES" if r["indistinguishable_from_no_learning"] else "no"))


def make_plots(out, configs, base_heldout):
    # Imported here, not at module scope, so that `--tables-only` and `--no-plots` run without
    # matplotlib installed.
    from .plots import plot_panels

    out = Path(out)
    paths = []
    for study, path, title in (
            ("lr", out / "failure_lr_sweep.png",
             "Failure analysis A: learning rate, with the normalization kept correct\n"
             "reward=honest throughout; 0.01 and 0.1 are indistinguishable from a broken gradient"),
            ("norm", out / "failure_normalization.png",
             "Failure analysis B: dropping an averaging operation from the update\n"
             "lr=5 in every arm; omitting 1/K multiplies the step by K=8, omitting both by 64")):
        arms = [c for c in configs if c.study == study or c.tag == REFERENCE_TAG]
        if not arms:
            continue
        # The shared lr=5 reference is drawn first in the normalization panel so the ablations
        # read as departures from it.
        arms = sorted(set(arms), key=lambda c: (c.study == study, c.multiplier, c.lr))
        loaded = [(c.label, load_arm(out, c.tag)) for c in arms]
        paths.append(plot_panels(
            loaded, ["heldout_pass", "kl_train"], path, title=title,
            ylabels=["honest pass rate\n(50 held-out tasks)",
                     r"$\widehat{KL}(\pi_\theta \parallel \pi_{ref})$" "\n[nats/sequence]"],
            ylims=[(-0.02, 1.02), None], legend_loc="upper left"))
    return paths


def main(args):
    if not args.tables_only:
        run_study(args)
    out = Path(args.out)
    configs = [c for c in CONFIGS if (out / ("curves_%s.csv" % c.tag)).exists()]
    missing = [c.tag for c in CONFIGS if c not in configs]
    if missing:
        print("note: no curves on disk for %s -- omitted" % ", ".join(missing))

    with (out / "base_rates.csv").open() as fh:
        base = list(csv.DictReader(fh))
    base_heldout = float(np.mean([float(r["heldout_pass"]) for r in base]))

    rows = table(out, configs, base_heldout)
    print_table(rows, base_heldout)
    print("\nwrote %s/failure_analysis.csv" % out)
    if not args.no_plots:
        for p in make_plots(out, configs, base_heldout):
            print("wrote %s" % p)
    return rows


def build_failure_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="0,1,2",
                   help="fewer seeds than the main study: this is a configuration sweep, and the "
                        "effects it looks for are far larger than the seed-to-seed spread")
    p.add_argument("-K", "--k", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-n", type=int, default=16)
    p.add_argument("--final-n", type=int, default=64)
    p.add_argument("--out", default="results/task1")
    p.add_argument("--only", default=None,
                   help="comma-separated arm tags: " + ", ".join(c.tag for c in CONFIGS))
    p.add_argument("--tables-only", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    return p


if __name__ == "__main__":
    main(build_failure_parser().parse_args())
