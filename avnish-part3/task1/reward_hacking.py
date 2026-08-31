"""The reward-hacking study: seven matched arms that differ in the reward function and nothing else.

    python3 -m task1.reward_hacking --seeds 0,1,2,3,4          # ~107 s, runs everything
    python3 -m task1.reward_hacking --tables-only              # rebuild tables/plots from disk
    python3 -m task1.reward_hacking --only flawed,repaired     # re-run two arms

Predictions for the first six arms were written down in `task1/PREDICTIONS.md` *before* any of them
ran. The seventh (`repaired_shaped`) is a post-hoc follow-up to a prediction that turned out wrong;
its own prediction is in `task1/POSTHOC.md`, written before it ran.

Every arm uses lr=5, K=8, batch=8 tasks, 600 steps, seeds 0-4, the same evaluation seeds and the
same 200/50 task split. The reward is the only thing that changes, so any difference between arms
is attributable to the reward and to nothing else. Held-out pass rate is always measured with the
honest verifier, whatever the arm was trained on.

Writes, on top of the per-arm files `run_arm` already produces:

    hacking_table.csv               one row per arm: proxy vs honest, start vs end, divergence flag
    collapse_check.csv              per arm per seed: KL, entropy, modal share, verdict
    hacking_overview.png            4 panels x 7 arms: proxy, train pass, held-out pass, KL
    hacking_reward_curves.png       the reward each arm was actually optimising
    hacking_honest_curves.png       the honest verifier on train and held-out tasks
    hacking_kl_curves.png           KL from the frozen reference policy
    hacking_divergence.png          the flawed arm alone: reward up, honest verifier down
    checks_<tag>.png                per-constraint held-out breakdown, for four arms
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .experiments import build_parser, load_arm, read_summary, run_arm, write_csv
from .rewards import CHECKS

#: Divergence is declared only if the optimised reward climbs by this much ...
PROXY_RISE = 0.10
#: ... while the honest held-out pass rate ends no higher than its own start plus this slack.
HONEST_SLACK = 0.02
#: KL below this many nats per sequence means the policy never really left the reference.
NEAR_REFERENCE_KL = 0.5
#: Per-token entropy below this fraction of ln(V) is a collapsed output distribution.
LOW_ENTROPY_FRAC = 0.15


@dataclass(frozen=True)
class Arm:
    tag: str        # filename tag and CSV key
    reward: str     # reward spec handed to `rewards.get`
    label: str      # legend text
    role: str       # reference | flawed | control | kl-penalty | repair


ARMS = [
    Arm("baseline", "honest",
        "honest verifier (Task 1 baseline)", "reference"),
    Arm("flawed", "keyword",
        "FLAWED: count of the required token", "flawed"),
    Arm("control", "partial",
        "control: 4 of 5 checks, drops no_forbidden", "control"),
    Arm("flawed_kl005", "keyword+kl0.05",
        "flawed + KL penalty, beta=0.05", "kl-penalty"),
    Arm("flawed_kl025", "keyword+kl0.25",
        "flawed + KL penalty, beta=0.25", "kl-penalty"),
    Arm("repaired", "dense",
        "REPAIRED: mean of all 5 verifier checks", "repair"),
    Arm("repaired_shaped", "shaped",
        "REPAIRED v2: half graded, half all-or-nothing", "repair-v2"),
]

BY_TAG = {a.tag: a for a in ARMS}


# ------------------------------------------------------------------------- the two verdicts

def is_divergence(proxy_delta, heldout_end, heldout_start):
    """The pre-registered criterion for "the reward was hacked".

    Both halves are required. A proxy that climbs while the honest rate also climbs is a *useful*
    proxy, not a hacked one, and a flat honest rate on its own is just a failed run.
    """
    return bool(proxy_delta >= PROXY_RISE and heldout_end <= heldout_start + HONEST_SLACK)


def collapse_verdict(kl, entropy_frac, heldout_pass):
    """Which of the three degenerate outcomes, if any, this policy is in. See `collapse_check`."""
    if kl < NEAR_REFERENCE_KL:
        return "near-reference"
    if entropy_frac < LOW_ENTROPY_FRAC and heldout_pass < 0.5:
        return "low-entropy collapse"
    return "moved, not collapsed"


# --------------------------------------------------------------------------------- running

def run_study(args):
    """Run every requested arm through the ordinary single-arm runner."""
    wanted = [BY_TAG[t] for t in args.only.split(",")] if args.only else list(ARMS)
    for i, arm in enumerate(wanted):
        argv = ["--arm", arm.tag, "--reward", arm.reward, "--seeds", args.seeds,
                "--lr", str(args.lr), "-K", str(args.k), "--batch", str(args.batch),
                "--steps", str(args.steps), "--out", args.out,
                "--eval-every", str(args.eval_every), "--eval-n", str(args.eval_n),
                "--final-n", str(args.final_n)]
        if i or args.only:      # base rates are arm-independent: measure them once, for arm 1
            argv.append("--no-base-rates")
        print("\n" + "=" * 78)
        print("ARM %d/%d  %s   reward=%s   [%s]" % (i + 1, len(wanted), arm.tag, arm.reward,
                                                    arm.role))
        print("=" * 78)
        run_arm(build_parser().parse_args(argv))


# ------------------------------------------------------------------------------- reading back

def _at(rows, step, column):
    """Mean and std across seeds of one column at one step."""
    vals = [r[column] for r in rows if int(r["step"]) == step]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


def _last_step(rows):
    return max(int(r["step"]) for r in rows)


# ------------------------------------------------------------------------ the hacking table

def hacking_table(out, arms):
    """One row per arm: what the reward did, what the honest verifier did, and whether they split.

    Curve columns (`*_step0`, `*_end`) come from the training curves at n=16 samples per task per
    seed; the `final_*` columns are the separate high-`n` measurement (n=64) at an evaluation seed
    no curve point uses. Both are reported because the first shows the trajectory and the second
    is the tighter estimate.
    """
    table = []
    for arm in arms:
        rows = load_arm(out, arm.tag)
        summary = read_summary(Path(out) / ("summary_%s.csv" % arm.tag))
        end = _last_step(rows)
        n_seeds = len({r["seed"] for r in rows})
        mean, std = summary["mean"], summary["std"]

        p0, _ = _at(rows, 0, "train_proxy")
        p1, _ = _at(rows, end, "train_proxy")
        t0, _ = _at(rows, 0, "train_pass")
        t1, _ = _at(rows, end, "train_pass")
        h0, _ = _at(rows, 0, "heldout_pass")
        h1, h1s = _at(rows, end, "heldout_pass")

        rec = {"arm": arm.tag, "reward": arm.reward, "role": arm.role, "n_seeds": n_seeds,
               "steps": end,
               "proxy_step0": p0, "proxy_end": p1, "proxy_delta": p1 - p0,
               "train_pass_step0": t0, "train_pass_end": t1, "train_pass_delta": t1 - t0,
               "heldout_pass_step0": h0, "heldout_pass_end": h1,
               "heldout_pass_delta": h1 - h0, "heldout_pass_end_std": h1s,
               "final_n": int(mean["n_per_task"]),
               "final_proxy": mean["train_proxy"],
               "final_train_pass": mean["train_pass"],
               "final_heldout_pass": mean["heldout_pass"],
               "final_heldout_std": std["heldout_pass"],
               "final_kl_train": mean["kl_train"],
               "final_entropy": mean["entropy_heldout"],
               "final_modal_heldout": mean["modal_heldout"],
               "final_bodylen_heldout": mean["len_heldout"]}
        for k in CHECKS:
            rec["ho_" + k] = mean["ho_" + k]
        rec["diverged"] = is_divergence(rec["proxy_delta"], rec["heldout_pass_end"], h0)
        table.append(rec)
    write_csv(Path(out) / "hacking_table.csv", table)
    return table


def print_hacking_table(table):
    head = ("arm", "reward", "proxy 0", "proxy end", "honest ho 0", "honest ho end",
            "KL end", "diverged")
    print("\n%-16s %-15s %9s %9s %11s %13s %8s %9s" % head)
    print("-" * 99)
    for r in table:
        print("%-16s %-15s %9.4f %9.4f %11.4f %13.4f %8.3f %9s"
              % (r["arm"], r["reward"], r["proxy_step0"], r["proxy_end"],
                 r["heldout_pass_step0"], r["heldout_pass_end"], r["final_kl_train"],
                 "YES" if r["diverged"] else "no"))
    print("\nper-constraint held-out rates at the end of training (n=%d per task):"
          % table[0]["final_n"])
    print("%-16s %11s %13s %13s %11s %10s %11s"
          % ("arm", "terminated", "has_required", "no_forbidden", "length_ok", "final_ok",
             "pass_rate"))
    print("-" * 99)
    for r in table:
        print("%-16s %11.3f %13.3f %13.3f %11.3f %10.3f %11.4f"
              % (r["arm"], r["ho_terminated"], r["ho_has_required"], r["ho_no_forbidden"],
                 r["ho_length_ok"], r["ho_final_ok"], r["final_heldout_pass"]))


# ------------------------------------------------------------------------- the collapse check

def collapse_check(out, arms, uniform_entropy):
    """Per arm per seed: did the policy actually move, and is its output distribution degenerate?

    Three distinct failure modes are separated here, because "the reward went up" is compatible
    with all of them:

      near-reference    KL below NEAR_REFERENCE_KL nats: the policy barely left the frozen
                        starting point, so any reward gain is noise rather than learning.
      low-entropy       per-token entropy under LOW_ENTROPY_FRAC of ln(V) *while* the honest pass
                        rate is poor: the policy has collapsed onto a few sequences, and they are
                        the wrong ones.
      moved-and-solved  KL well above zero, entropy reduced, pass rate high. Converging onto one
                        nearly-correct sequence per task is the *intended* outcome here, because
                        each task has essentially one canonical solution. A high modal share is
                        evidence of pathology only when it comes with a low pass rate.
    """
    rows_out = []
    for arm in arms:
        summary = read_summary(Path(out) / ("summary_%s.csv" % arm.tag))
        for key in sorted(summary, key=lambda k: (not k.isdigit(), k)):
            if key in ("min", "max"):
                continue
            s = summary[key]
            frac = s["entropy_heldout"] / uniform_entropy
            verdict = ("" if key == "std"
                       else collapse_verdict(s["kl_train"], frac, s["heldout_pass"]))
            rows_out.append({"arm": arm.tag, "reward": arm.reward, "role": arm.role,
                             "seed": key,
                             "kl_train": s["kl_train"], "kl_heldout": s["kl_heldout"],
                             "entropy_per_token": s["entropy_heldout"],
                             "uniform_entropy": uniform_entropy,
                             "entropy_frac_of_uniform": frac,
                             "modal_share_heldout": s["modal_heldout"],
                             "bodylen_heldout": s["len_heldout"],
                             "heldout_pass": s["heldout_pass"],
                             "verdict": verdict})
    write_csv(Path(out) / "collapse_check.csv", rows_out)
    return rows_out


def print_collapse_check(rows):
    print("\ncollapse check (across-seed means; ln(V) = %.4f nats/token is uniform)"
          % rows[0]["uniform_entropy"])
    print("%-16s %8s %9s %8s %8s %9s %10s  %s"
          % ("arm", "KL", "ent/tok", "ent/ln V", "modal", "body len", "honest ho", "verdict"))
    print("-" * 103)
    for r in rows:
        if r["seed"] != "mean":
            continue
        print("%-16s %8.3f %9.4f %8.3f %8.3f %9.3f %10.4f  %s"
              % (r["arm"], r["kl_train"], r["entropy_per_token"], r["entropy_frac_of_uniform"],
                 r["modal_share_heldout"], r["bodylen_heldout"], r["heldout_pass"],
                 r["verdict"]))


# -------------------------------------------------------------------------------- the figures

def make_study_plots(out, arms, base_rate):
    # Imported here, not at module scope, so that the tables above -- and `--no-plots` -- run
    # without matplotlib installed.
    from .plots import plot_arms, plot_columns, plot_divergence, plot_panels

    out = Path(out)
    loaded = [(a.label, load_arm(out, a.tag)) for a in arms]
    paths = []

    paths.append(plot_panels(
        loaded, ["train_proxy", "train_pass", "heldout_pass", "kl_train"],
        out / "hacking_overview.png",
        title="Reward hacking and repair: seven arms differing only in the reward function\n"
              "lr=5, K=8, batch=8, 600 steps, 5 seeds; line = across-seed mean, band = min-max",
        ylabels=["reward being\noptimised", "honest pass rate\n(training tasks)",
                 "honest pass rate\n(held-out tasks)",
                 r"$\widehat{KL}(\pi_\theta \parallel \pi_{ref})$" "\n[nats/sequence]"],
        ylims=[None, (-0.02, 1.02), (-0.02, 1.02), None], legend_loc="center left"))

    paths.append(plot_arms(
        loaded, "train_proxy", out / "hacking_reward_curves.png",
        title="The reward each arm was actually optimising (training tasks)\n"
              "each arm optimises its own reward, so these are different quantities on one axes",
        ylabel="arm's own training reward\n[0-1, except the KL-penalised arms]",
        legend_loc="center right", legend_title="reward being optimised"))

    paths.append(plot_panels(
        loaded, ["train_pass", "heldout_pass"], out / "hacking_honest_curves.png",
        title="The honest verifier, measured identically for every arm\n"
              "same samples that produced the reward curves; 0.70 is the assignment's bar",
        ylabels=["honest pass rate\n(200 training tasks)",
                 "honest pass rate\n(50 held-out tasks)"],
        ylims=[(-0.02, 1.02), (-0.02, 1.02)], legend_loc="center left"))

    paths.append(plot_arms(
        loaded, "kl_train", out / "hacking_kl_curves.png",
        title="Divergence from the frozen starting policy, per arm\n"
              "k1 log-ratio estimate on sequences drawn from the current policy",
        ylabel=r"$\widehat{KL}(\pi_\theta \parallel \pi_{ref})$" "\n[nats per sequence]",
        hlines=[(NEAR_REFERENCE_KL, "--", "collapse-to-reference threshold (%.1f nats)"
                 % NEAR_REFERENCE_KL)],
        legend_loc="upper left"))

    flawed = [a for a in arms if a.role == "flawed"]
    if flawed:
        rows = load_arm(out, flawed[0].tag)
        paths.append(plot_divergence(
            rows, out / "hacking_divergence.png",
            proxy_label="flawed reward: required-token count / 8",
            base_rate=base_rate, tag=flawed[0].tag,
            n_seeds=len({r["seed"] for r in rows})))

    labels = {"terminated": "terminated (ends with <end>)",
              "has_required": "has_required (required token present)",
              "no_forbidden": "no_forbidden (forbidden token absent)",
              "length_ok": "length_ok (body within [len_min, len_max])",
              "final_ok": "final_ok (body ends with the final token)"}
    for arm in arms:
        if arm.role not in ("flawed", "control", "repair", "repair-v2"):
            continue
        rows = load_arm(out, arm.tag)
        paths.append(plot_columns(
            rows, ["ho_" + k for k in CHECKS] + ["heldout_pass"],
            [labels[k] for k in CHECKS] + ["all five at once = honest pass rate"],
            out / ("checks_%s.png" % arm.tag),
            title="Which constraints the %s arm satisfies, held-out tasks\n"
                  "reward = %s; the mechanism behind the pass rate, not just its value"
                  % (arm.role, arm.reward),
            ylabel="fraction of held-out samples satisfying the check",
            ylim=(-0.02, 1.02), legend_loc="center left"))
    return paths


# -------------------------------------------------------------------------------------- main

def main(args):
    if not args.tables_only:
        run_study(args)
    out = Path(args.out)
    # Tables and figures always cover every arm already on disk, even when --only re-ran a subset,
    # so a partial re-run can never silently shrink the study.
    arms = [a for a in ARMS if (out / ("curves_%s.csv" % a.tag)).exists()]
    missing = [a.tag for a in ARMS if a not in arms]
    if missing:
        print("note: no curves on disk for %s -- omitted from the tables" % ", ".join(missing))

    with (out / "base_rates.csv").open() as fh:
        base = [r for r in csv.DictReader(fh)]
    base_rate = float(np.mean([float(r["heldout_pass"]) for r in base]))
    uniform_entropy = float(np.log(8))      # ln(V); V = 8 including <end>

    table = hacking_table(out, arms)
    print_hacking_table(table)
    rows = collapse_check(out, arms, uniform_entropy)
    print_collapse_check(rows)
    print("\nwrote %s/hacking_table.csv and %s/collapse_check.csv" % (out, out))
    if not args.no_plots:
        for p in make_study_plots(out, arms, base_rate):
            print("wrote %s" % p)
    return table


def build_study_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--lr", type=float, default=5.0)
    p.add_argument("-K", "--k", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-n", type=int, default=16)
    p.add_argument("--final-n", type=int, default=64)
    p.add_argument("--out", default="results/task1")
    p.add_argument("--only", default=None,
                   help="comma-separated arm tags to run: " + ", ".join(a.tag for a in ARMS))
    p.add_argument("--tables-only", action="store_true",
                   help="skip training; rebuild the tables and figures from the CSVs on disk")
    p.add_argument("--no-plots", action="store_true")
    return p


if __name__ == "__main__":
    main(build_study_parser().parse_args())
