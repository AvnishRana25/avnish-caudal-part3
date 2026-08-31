"""Traceability check: every decimal in a report must trace to a saved raw result.

    PYTHONPATH=. python3 tools/trace_numbers.py task1-report.md results/task1
    PYTHONPATH=. python3 tools/trace_numbers.py review.md results/task3 task-review \
        task3/replacement_tests

The brief for this submission requires that every number in the reports be traceable to saved raw
results. This tool mechanises that check rather than trusting a read-through. It builds the set of
values that the named source trees *can* justify:

  * every numeric cell in every CSV under a source directory;
  * every numeric scalar in every JSON there (wall-clock times, config echoes);
  * the across-row mean and sample std of every numeric CSV column, grouped by `step` when the file
    has one and globally when it does not -- these are the aggregates a report legitimately quotes
    from per-seed rows (curve means, base-rate means across seeds);
  * every numeric literal in every plain-text artefact there (`.txt` logs, `.md`, `.py`, `.sh`,
    `.json`), which is how a report quotes a per-test failure message or a value fixed by a
    specification rather than measured;

then expands each value to its half-up roundings at 1-7 decimal places, and flags any decimal
literal in the report that is not in the resulting set.

The source directories are named per report, deliberately, because they are not equivalent kinds of
evidence. `results/task1` and `results/task3` hold measurements. `task-review` holds the artefacts
under audit, so a decimal traced to it is a quotation from the specification or from the bundle's
own tests, not a result. Passing only the measurement directory keeps the check at its strictest;
passing more of them widens what counts as justified, and the widening is visible in the command.

Flagged literals are not automatically wrong: differences, ratios and percentages are computed from
raw values and will not appear verbatim in any file. The point is that the flagged list must be
short enough to check by eye, and every entry on it must have a stated derivation. Exit status is 1
when anything is flagged, so a draft's flag list can be reviewed and then explained.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP, getcontext
from pathlib import Path

getcontext().prec = 60

#: Decimal literals in prose and tables: optional sign, at least one digit after the point.
NUMBER = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")

NUMERIC = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?")

#: Any numeric literal, for scanning plain-text artefacts.
LITERAL = re.compile(r"-?\d+(?:\.\d+)?")

#: Artefact kinds whose numeric literals count as saved: logs, manifests, specs, test sources.
TEXT_SUFFIXES = {".txt", ".md", ".py", ".sh", ".json", ".csv", ".yaml", ".yml", ".cfg", ".ini"}


#: Values that are definitionally part of the write-up rather than measurements: thresholds and
#: configuration declared in source, and small exact fractions stated in the text.
ALLOWED = {
    "0.10": "PROXY_RISE, reward_hacking.py",
    "0.02": "HONEST_SLACK, reward_hacking.py",
    "0.5": "NEAR_REFERENCE_KL / SHAPE_WEIGHT",
    "0.15": "LOW_ENTROPY_FRAC, reward_hacking.py",
    "0.05": "policy init sigma; KL beta",
    "0.25": "KL beta",
    "0.70": "the assignment's calibration bar",
    "0.01": "learning-rate arm",
    "0.1": "learning-rate arm",
    "0.2": "1/5, dense's marginal payment for the fifth check",
    "0.6": "1 - 0.5*4/5, shaped's marginal payment for the fifth check",
    "0.8": "4/5, reward already banked at four of five checks",
    "0.0": "zero",
    "1.0": "one",
    "2.0794": "ln(8), uniform per-token entropy",
}


def _dec(text):
    try:
        return Decimal(text.strip())
    except Exception:
        return None


def _mean(vals):
    return sum(vals) / Decimal(len(vals))


def _std(vals):
    """Sample std (ddof=1), matching numpy's `np.std(..., ddof=1)` used by the runners."""
    if len(vals) < 2:
        return None
    m = _mean(vals)
    var = sum((v - m) ** 2 for v in vals) / Decimal(len(vals) - 1)
    return var.sqrt()


def csv_values(results):
    """Cells plus per-step and global column aggregates, for every CSV under `results`."""
    vals = set()
    for path in sorted(Path(results).rglob("*.csv")):
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        groups = defaultdict(lambda: defaultdict(list))
        for row in rows:
            key = row.get("step", "")
            for col, cell in row.items():
                if cell is None or not NUMERIC.fullmatch((cell or "").strip()):
                    continue
                d = _dec(cell)
                if d is None:
                    continue
                vals.add(d)
                groups[key][col].append(d)
                if key != "":
                    groups[""][col].append(d)
        for by_col in groups.values():
            for series in by_col.values():
                vals.add(_mean(series))
                s = _std(series)
                if s is not None:
                    vals.add(s)
                vals.add(min(series))
                vals.add(max(series))
    return vals


def json_values(results):
    """Every numeric scalar in every JSON under `results`, at any nesting depth."""
    vals = set()

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, bool):
            pass
        elif isinstance(node, (int, float)):
            vals.add(Decimal(repr(node)))

    for path in sorted(Path(results).rglob("*.json")):
        try:
            walk(json.loads(path.read_text()))
        except Exception:
            continue
    return vals


def text_values(results):
    """Every numeric literal in every plain-text artefact under `results`.

    Covers what CSV and JSON parsing cannot reach: a per-test failure message in a captured log
    (`expected 0.13, got 0.12`), a threshold stated in a specification, an input value written into
    a test. A report that quotes one of those is quoting something saved, which is what the
    traceability requirement asks for.
    """
    vals = set()
    for path in sorted(Path(results).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        for m in LITERAL.finditer(text):
            d = _dec(m.group(0))
            if d is not None:
                vals.add(d)
    return vals


def roundings(values, places=range(1, 8)):
    """Every half-up rounding of every raw value, as the strings a report would print.

    Magnitudes only: `scan` strips the sign from the report literal, because a report legitimately
    quotes a signed difference in either direction (and may write a typographic minus rather than a
    hyphen), so the comparison is on magnitude and the sign is carried by the surrounding prose.
    """
    out = set()
    for v in values:
        try:
            v = abs(v)
            out.add(format(v, "f"))
            for p in places:
                r = v.quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP)
                out.add(format(r, "f"))
                out.add(format(r.normalize(), "f"))
        except Exception:
            continue
    return out


def scan(report, allowed):
    text = Path(report).read_text()
    flagged = []
    for m in NUMBER.finditer(text):
        key = m.group(0).lstrip("-")
        if key in ALLOWED or key in allowed:
            continue
        flagged.append((text.count("\n", 0, m.start()) + 1, m.group(0)))
    return flagged


def check(report, results):
    """`results` is one source directory or a list of them; see the module docstring."""
    roots = [results] if isinstance(results, (str, Path)) else list(results)
    raw = set()
    for root in roots:
        raw |= csv_values(root) | json_values(root) | text_values(root)
    return raw, scan(report, roundings(raw))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report")
    p.add_argument("results", nargs="+", help="one or more source directories")
    args = p.parse_args()

    raw, flagged = check(args.report, args.results)
    print("%s: %d distinct raw or aggregate values available"
          % (", ".join(args.results), len(raw)))
    if not flagged:
        print("%s: every decimal literal traces to a saved value" % args.report)
        return 0
    print("\n%s: %d literal(s) with no verbatim source -- each must be a stated derivation:"
          % (args.report, len(flagged)))
    for line, lit in flagged:
        print("  line %-5d %s" % (line, lit))
    return 1


if __name__ == "__main__":
    sys.exit(main())
