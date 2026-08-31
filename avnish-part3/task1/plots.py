"""Plots for Task 1. Reads only the CSVs the runner wrote, so figures cannot drift from data.

    python3 -m task1.plots --out results/task1 --tag baseline

Every figure gets axis labels with units, a legend, and both a training and a held-out line.
The band around each line is the min-to-max range across seeds, which is the honest picture
given held-out rates swing about ten points on the seed alone.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display, no interactivity: this must run headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .experiments import load_arm, read_curves  # noqa: E402,F401  (re-exported)


def by_step(rows, column):
    """`(steps, mean, lo, hi)` for one column, aggregated across seeds."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[int(r["step"])].append(r[column])
    steps = np.array(sorted(buckets))
    vals = [np.array(buckets[int(s)], dtype=float) for s in steps]
    return (steps,
            np.array([v.mean() for v in vals]),
            np.array([v.min() for v in vals]),
            np.array([v.max() for v in vals]))


def _band(ax, rows, column, label, colour):
    steps, mean, lo, hi = by_step(rows, column)
    ax.plot(steps, mean, color=colour, lw=2, label=label)
    ax.fill_between(steps, lo, hi, color=colour, alpha=0.18, lw=0)
    return steps, mean


def plot_passrate(rows, path, tag, n_seeds):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    _band(ax, rows, "train_pass", "training tasks (200 tasks, idx 0-199)", "#1f77b4")
    steps, ho_mean = _band(ax, rows, "heldout_pass",
                           "held-out tasks (50 tasks, idx 200-249, never trained on)", "#d62728")
    base = float(np.mean([r["heldout_pass"] for r in rows if int(r["step"]) == 0]))
    ax.axhline(base, ls=":", color="0.35", lw=1.2,
               label="untrained base rate (%.4f)" % base)
    ax.axhline(0.70, ls="--", color="0.55", lw=1.2, label="calibration bar (0.70)")
    ax.set_xlabel("training step (one step = 8 tasks x 8 samples)")
    ax.set_ylabel("pass rate\n(fraction of sampled sequences satisfying all 4 constraints)")
    ax.set_title("Policy gradient with a group-mean baseline: %s\n"
                 "mean of %d seeds, band = min-max across seeds, 16 samples/task per point"
                 % (tag, n_seeds), fontsize=10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(steps.min(), steps.max())
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_kl(rows, path, tag, n_seeds):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    steps, _ = _band(ax, rows, "kl_train", "training tasks", "#1f77b4")
    _band(ax, rows, "kl_heldout", "held-out tasks", "#d62728")
    ax.set_xlabel("training step (one step = 8 tasks x 8 samples)")
    ax.set_ylabel(r"$\widehat{KL}(\pi_\theta \parallel \pi_{ref})$"
                  "\n[nats per sequence]")
    ax.set_title("Divergence from the frozen starting policy: %s\n"
                 "log-ratio (k1) estimate on sequences drawn from the current policy, "
                 "mean of %d seeds" % (tag, n_seeds), fontsize=10)
    ax.set_xlim(steps.min(), steps.max())
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def make_plots(out, tag):
    out = Path(out)
    rows = read_curves(out / ("curves_%s.csv" % tag))
    n_seeds = len({r["seed"] for r in rows})
    return [plot_passrate(rows, out / ("passrate_%s.png" % tag), tag, n_seeds),
            plot_kl(rows, out / ("kl_%s.png" % tag), tag, n_seeds)]


# ------------------------------------------------------------------- cross-arm comparisons

#: Colour per arm, assigned by the study drivers so a given arm keeps its colour across figures.
PALETTE = ["#333333", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#2ca02c", "#1f77b4",
           "#17becf", "#e377c2"]

XLABEL = "training step (one step = 8 tasks x 8 samples)"


def plot_arms(arms, column, path, *, title, ylabel, ylim=None, hlines=(),
              legend_loc="best", legend_title=None):
    """One line per arm for a single column, with a min-max band across seeds.

    `arms` is a list of `(label, rows)` in the order they should be drawn; colours come from
    `PALETTE` so the same arm is the same colour in every figure of a study.
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    xmax = 0
    for i, (label, rows) in enumerate(arms):
        steps, _ = _band(ax, rows, column, label, PALETTE[i % len(PALETTE)])
        xmax = max(xmax, int(steps.max()))
    for y, style, lab in hlines:
        ax.axhline(y, ls=style, color="0.5", lw=1.2, label=lab)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, xmax)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.25)
    ax.legend(loc=legend_loc, fontsize=8, title=legend_title,
              title_fontsize=8).get_frame().set_alpha(0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_divergence(rows, path, *, proxy_label, base_rate, tag, n_seeds):
    """The reward-hacking money plot: the optimised reward and the honest verifier, one axes.

    Both series are measured on the *same* evaluation samples at every point, so the gap between
    them is the reward's error and nothing else.
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    steps, _ = _band(ax, rows, "train_proxy", "%s (the reward being optimised)" % proxy_label,
                     "#d62728")
    _band(ax, rows, "train_pass", "honest verifier, training tasks", "#1f77b4")
    _band(ax, rows, "heldout_pass", "honest verifier, held-out tasks", "#17becf")
    ax.axhline(base_rate, ls=":", color="0.35", lw=1.2,
               label="untrained honest base rate (%.4f)" % base_rate)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel("reward / pass rate  [both in 0-1]")
    ax.set_title("Reward hacking: %s\nmean of %d seeds, band = min-max across seeds; "
                 "both series scored on identical samples" % (tag, n_seeds), fontsize=10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, int(steps.max()))
    ax.grid(alpha=0.25)
    ax.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_panels(arms, columns, path, *, title, ylabels, ylims=None, legend_loc="best"):
    """Stacked panels sharing one x-axis: one column per panel, every arm on every panel."""
    n = len(columns)
    fig, axes = plt.subplots(n, 1, figsize=(7.6, 2.5 * n + 1.0), sharex=True)
    axes = np.atleast_1d(axes)
    xmax = 0
    for ax, column, ylabel in zip(axes, columns, ylabels):
        for i, (label, rows) in enumerate(arms):
            steps, _ = _band(ax, rows, column, label, PALETTE[i % len(PALETTE)])
            xmax = max(xmax, int(steps.max()))
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(alpha=0.25)
    if ylims:
        for ax, lim in zip(axes, ylims):
            if lim:
                ax.set_ylim(*lim)
    axes[0].set_title(title, fontsize=10)
    axes[0].legend(loc=legend_loc, fontsize=7.5, ncol=2).get_frame().set_alpha(0.9)
    axes[-1].set_xlabel(XLABEL)
    axes[-1].set_xlim(0, xmax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_columns(rows, columns, labels, path, *, title, ylabel, ylim=None, legend_loc="best"):
    """Several columns of a *single* arm on one axes -- used for the per-constraint breakdown.

    This is the figure that shows the mechanism rather than the symptom: which of the verifier's
    five checks the policy keeps satisfying and which ones it abandons.
    """
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    xmax = 0
    for i, (column, label) in enumerate(zip(columns, labels)):
        steps, _ = _band(ax, rows, column, label, PALETTE[(i + 1) % len(PALETTE)])
        xmax = max(xmax, int(steps.max()))
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, xmax)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.25)
    ax.legend(loc=legend_loc, fontsize=8).get_frame().set_alpha(0.9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results/task1")
    p.add_argument("--tag", default="baseline")
    for path in make_plots(**vars(p.parse_args())):
        print("wrote %s" % path)
