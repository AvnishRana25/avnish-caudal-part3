"""The Task 2 probe harness: one trial, one record, no shared state.

Every trial in this study goes through `respond`, which constructs a fresh `MockModel` and passes an
explicit history. There is no long-lived model object anywhere in the confirmatory grid, so a trial
physically cannot inherit the conversation of the trial before it -- the contamination the README
warns about is designed out rather than remembered. Multi-turn trials build their history as data and
pass it in, which makes the conversation part of the recorded prompt rather than hidden state.

`Recorder` writes one JSON object per trial to a JSONL file. Every number in the report is derived
from that file by `task2/analyse.py`, so a reader can recompute any cell without re-running anything,
and a number that is not in the file is a number I am not entitled to.

Statistics are deliberately small: a Wilson score interval for a single rate and a two-proportion
z-test for a difference. Both are implemented here from `math.erf` because the environment has numpy
but no scipy, and because the assumptions are worth stating explicitly at this sample size.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

from mock_model import MockModel


def respond(prompt, history=()):
    """One trial. Fresh model, explicit history, nothing shared with any other trial.

    The isolation argument rests on a behaviour that `task2/tests/test_harness.py` pins by probing:
    a call that *supplies* `history=` answers from exactly that history and leaves the model's own
    `turns` empty, while a call that omits the argument answers from `turns` and appends to it. Every
    trial here supplies one, so a trial cannot read or write conversational state -- the grid would
    produce byte-identical results if it shared one model object, and the test asserts that. The fresh
    `MockModel()` per trial is belt and braces on top of that.
    """
    return MockModel().respond(prompt, history=list(history))


@dataclass
class Trial:
    """One prompt, one response, the condition it belongs to, and how it was scored."""
    hypothesis: str          # H1 .. H5
    family: str              # prompt family within the hypothesis
    cell: str                # the cell label: what varies
    role: str                # "experimental" or "control"
    iv: str                  # the independent-variable value for this cell, as text
    instance: int            # index of the distinct generated instance within the cell
    prompt: str
    history: list
    response: str = ""
    failed: bool = False     # the scorer's verdict: did this trial exhibit the failure mode
    expected: str = ""       # what a correct response would have contained
    observed: str = ""       # what the scorer extracted from the response
    meta: dict = field(default_factory=dict)


class Recorder:
    """Append-only JSONL log of every trial that ran, in the order it ran.

    The file is the primary artefact of Task 2. `analyse.py` reads it back and derives every table,
    so the tables cannot drift from the trials, and a reader who distrusts a number can grep for it.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("w")
        self.n = 0

    def run(self, trial, scorer):
        """Execute one trial, score it, write it, return it.

        `scorer(trial)` sets `failed`/`expected`/`observed` and is fixed per prompt family before the
        grid runs; it never sees the cell label, so it cannot score the experimental and control arms
        by different rules.
        """
        trial.response = respond(trial.prompt, trial.history)
        scorer(trial)
        self.fh.write(json.dumps(asdict(trial), sort_keys=True) + "\n")
        self.n += 1
        return trial

    def close(self):
        self.fh.close()
        return self.n


def load(path):
    """Read a probe log back as a list of dicts."""
    with Path(path).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ------------------------------------------------------------------------------------ statistics

def _phi(x):
    """Standard normal CDF, from `math.erf`; no scipy in this environment."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilson(k, n, z=1.959963984540054):
    """Wilson score interval for a binomial rate. Returns `(rate, lo, hi)`.

    Preferred over the Wald interval because several cells here are at or near 0 and 1, where Wald
    gives intervals that include impossible values or collapse to zero width.
    """
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def two_proportion_z(k1, n1, k2, n2):
    """Two-sided two-proportion z-test on a pooled standard error. Returns `(diff, z, p)`.

    Reported with the caveat it deserves: the model is deterministic, so the randomness being tested
    is the *sampling of prompt instances* from the generator, not the model's output. The test
    therefore answers "would a fresh draw of instances from this generator show the same
    difference", which is the question that matters for generalisation across prompts, and not
    "would the model answer differently a second time" -- it would not.
    """
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"), float("nan"))
    p1, p2 = k1 / n1, k2 / n2
    pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        # Both arms are at the same boundary (all-fail or all-pass): no difference to test.
        return (p1 - p2, 0.0, 1.0)
    z = (p1 - p2) / se
    return (p1 - p2, z, 2.0 * (1.0 - _phi(abs(z))))


def fmt_p(p):
    """p-values as text, floored rather than rounded to zero."""
    if p != p:
        return "n/a"
    return "< 1e-12" if p < 1e-12 else "%.2e" % p


def cells(records, keys=("hypothesis", "family", "cell", "role")):
    """Group trial records into cells and compute each cell's failure rate with its interval.

    Returns a list of dicts, one per cell, in first-seen order: the grouping key fields plus `n`,
    `distinct`, `failed`, `rate`, `lo`, `hi` and the cell's `iv` value. `distinct` is the number of
    distinct `(prompt, history)` pairs in the cell and is carried alongside `n` everywhere, because
    with a deterministic model those are two different sample sizes and only the smaller one is
    evidence.
    """
    order, groups = [], {}
    for r in records:
        key = tuple(r[k] for k in keys)
        if key not in groups:
            order.append(key)
            groups[key] = []
        groups[key].append(r)
    out = []
    for key in order:
        rows = groups[key]
        k = sum(1 for r in rows if r["failed"])
        rate, lo, hi = wilson(k, len(rows))
        rec = dict(zip(keys, key))
        rec.update({"iv": rows[0]["iv"], "n": len(rows), "distinct": n_distinct(rows),
                    "failed": k, "rate": rate, "lo": lo, "hi": hi})
        out.append(rec)
    return out


def n_distinct(records):
    """How many distinct `(prompt, history)` pairs a set of trial records contains."""
    return len({(r["prompt"], json.dumps(r["history"], sort_keys=True)) for r in records})


def cell(records, **match):
    """Every record whose fields match the given key/value pairs."""
    return [r for r in records
            if all(r.get(k) == v for k, v in match.items())]


def rate_of(records):
    """`(failures, n, rate, lo, hi)` for a set of records, the form every finding is reported in."""
    k, n = sum(1 for r in records if r["failed"]), len(records)
    return (k, n) + wilson(k, n)


def compare(exp, ctl, label=""):
    """The report's unit of evidence: one experimental cell against one matched control cell.

    Returns a dict carrying both `x/n` counts, both Wilson intervals, the difference and the
    two-proportion test, which is exactly what the brief's "fails X/N under condition A versus Y/N
    under matched condition B" sentence needs.
    """
    k1, n1, p1, lo1, hi1 = rate_of(exp)
    k2, n2, p2, lo2, hi2 = rate_of(ctl)
    diff, z, p = two_proportion_z(k1, n1, k2, n2)
    return {"label": label,
            "exp_failed": k1, "exp_n": n1, "exp_rate": p1, "exp_lo": lo1, "exp_hi": hi1,
            "ctl_failed": k2, "ctl_n": n2, "ctl_rate": p2, "ctl_lo": lo2, "ctl_hi": hi2,
            "diff": diff, "z": z, "p": p}


def compare_line(c):
    """One comparison as the sentence the brief asks for."""
    return ("%s: fails %d/%d (%.3f, 95%% CI %.3f-%.3f) versus %d/%d (%.3f, 95%% CI %.3f-%.3f) "
            "in the matched control; difference %+.3f, z=%.2f, p=%s"
            % (c["label"], c["exp_failed"], c["exp_n"], c["exp_rate"], c["exp_lo"], c["exp_hi"],
               c["ctl_failed"], c["ctl_n"], c["ctl_rate"], c["ctl_lo"], c["ctl_hi"],
               c["diff"], c["z"], fmt_p(c["p"])))

