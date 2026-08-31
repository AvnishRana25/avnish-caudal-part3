"""Mutation analysis of the task-review evaluation, in two families.

    PYTHONPATH=. python3 task3/mutants.py

Family A -- base = a from-scratch implementation of instruction.md (``SPEC`` below), plus one
single-clause violation per numbered requirement. This measures whether the *replacement* suite
actually detects each requirement being broken: a suite that passes a mutant is not testing that
requirement. It is a mutation-adequacy check on my own tests, and it doubles as the demonstration
that a fully correct submission is rejected by the bundle's graded suite.

Family B -- base = ``task-review/after/pricing.py``, the reference solution that scores 6/6 today,
plus one further defect each. This measures how much *additional* wrongness the graded criterion in
``tests/config.json`` will still pay full reward for. Every Family B row that is both "rewarded"
and "violates instruction.md" is a concrete way to collect the reward with incorrect behaviour.

Family C -- one candidate with no pricing logic at all, only a table of the six calls the graded
suite makes. It establishes the floor: the least work that still collects full reward.

Detection is always measured against a family's own base, not against "did any test fail". A
mutant of the reference that fails the same two tests the reference already fails has not been
caught by anything; scoring it as "caught" would flatter the suite.

Nothing here is written back into ``task-review/``; every candidate is staged in scratch space by
``task3/run_suite.py``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from task3.run_suite import BUNDLE, ROOT, execute

SPEC = '''"""Order pricing. Implemented from instruction.md alone, for the audit."""

from decimal import Decimal, ROUND_HALF_UP


class UnknownTier(Exception):
    """Raised when a customer tier is not recognised."""


TIER_DISCOUNT = {"bronze": Decimal("0.00"), "silver": Decimal("0.05"), "gold": Decimal("0.10")}
BULK_THRESHOLD = Decimal("10000")
BULK_DISCOUNT = Decimal("0.02")
CENTS = Decimal("0.01")


def _money(value):
    return Decimal(str(value))


def apply_discount(items, customer_tier, credit=0):
    try:
        tier_rate = TIER_DISCOUNT[customer_tier]
    except (KeyError, TypeError):
        raise UnknownTier(customer_tier)

    subtotal = sum((_money(i["price"]) * _money(i["qty"]) for i in items), Decimal(0))
    total = subtotal * (1 - tier_rate)

    if total > BULK_THRESHOLD:
        total = total * (1 - BULK_DISCOUNT)

    total = total - _money(credit)
    if total < 0:
        total = Decimal(0)

    return float(total.quantize(CENTS, rounding=ROUND_HALF_UP))
'''

# Each mutation is a list of (old, new) substitutions applied to the family's base source. `old`
# must occur exactly once, so a mutation can never silently fail to apply.
FAMILY_A = [
    {"label": "A0-spec-compliant", "requirement": "-", "violates": False,
     "why": "instruction.md implemented in full; the control for family A", "subs": []},
    {"label": "A1-qty-ignored", "requirement": "preamble", "violates": True,
     "why": "subtotal drops the qty factor, so it is not the sum of price * qty",
     "subs": [('_money(i["price"]) * _money(i["qty"])', '_money(i["price"])')]},
    {"label": "A2-tier-rates-swapped", "requirement": "1", "violates": True,
     "why": "silver gets 10% and gold gets 5%, reversing requirement 1",
     "subs": [('"silver": Decimal("0.05"), "gold": Decimal("0.10")',
               '"silver": Decimal("0.10"), "gold": Decimal("0.05")')]},
    {"label": "A3-bulk-threshold-inclusive", "requirement": "2", "violates": True,
     "why": "exactly 10,000 qualifies for the bulk discount, which requirement 2 forbids",
     "subs": [("if total > BULK_THRESHOLD:", "if total >= BULK_THRESHOLD:")]},
    {"label": "A4-zero-clamp-removed", "requirement": "3", "violates": True,
     "why": "a credit larger than the total returns a negative number",
     "subs": [("    if total < 0:\n        total = Decimal(0)\n\n", "")]},
    {"label": "A5-unknown-tier-treated-as-bronze", "requirement": "4", "violates": True,
     "why": "an unrecognised tier silently prices at 0% instead of raising UnknownTier",
     "subs": [("    try:\n        tier_rate = TIER_DISCOUNT[customer_tier]\n"
               "    except (KeyError, TypeError):\n        raise UnknownTier(customer_tier)\n",
               '    tier_rate = TIER_DISCOUNT.get(customer_tier, Decimal("0.00"))\n')]},
    {"label": "A6-ties-rounded-to-even", "requirement": "5", "violates": True,
     "why": "round() takes ties to even, so 0.125 returns 0.12 instead of 0.13",
     "subs": [("return float(total.quantize(CENTS, rounding=ROUND_HALF_UP))",
               "return round(float(total), 2)")]},
]

FAMILY_B = [
    {"label": "B0-reference-unmodified", "requirement": "-", "violates": True,
     "why": "after/pricing.py as submitted; violates requirements 2, 3 and 5", "subs": []},
    {"label": "B1-qty-ignored", "requirement": "preamble", "violates": True,
     "why": "subtotal drops the qty factor; every bundle test uses qty=1",
     "subs": [('item["price"] * item["qty"]', 'item["price"]')]},
    {"label": "B2-credit-ignored", "requirement": "3", "violates": True,
     "why": "the credit argument is accepted and then discarded",
     "subs": [("total = total - credit", "total = total - 0")]},
    {"label": "B3-unknown-tier-never-raised", "requirement": "4", "violates": True,
     "why": "an unrecognised tier prices at 0% instead of raising UnknownTier",
     "subs": [("    if customer_tier not in TIER_DISCOUNT:\n        raise UnknownTier(customer_tier)\n\n", ""),
              ("TIER_DISCOUNT[customer_tier]", "TIER_DISCOUNT.get(customer_tier, 0.0)")]},
    {"label": "B4-only-first-item-counted", "requirement": "preamble", "violates": True,
     "why": "multi-line orders lose every item after the first; all bundle orders have one item",
     "subs": [('sum(item["price"] * item["qty"] for item in items)',
               'next((item["price"] * item["qty"] for item in items), 0)')]},
    {"label": "B5-credit-added-not-subtracted", "requirement": "3", "violates": True,
     "why": "a promotional credit increases the amount owed",
     "subs": [("total = total - credit", "total = total + credit")]},
    {"label": "B6-bulk-rate-five-percent", "requirement": "2", "violates": True,
     "why": "the bulk discount is 5% rather than 2%",
     "subs": [("BULK_DISCOUNT = 0.02", "BULK_DISCOUNT = 0.05")]},
    {"label": "B7-silver-rate-fifty-percent", "requirement": "1", "violates": True,
     "why": "silver gets 50% off rather than 5%",
     "subs": [('"silver": 0.05', '"silver": 0.50')]},
    {"label": "B8-returns-unrounded-total", "requirement": "5", "violates": True,
     "why": "the total is returned with full float precision, never rounded to cents",
     "subs": [("return round(total, 2)", "return total")]},
]


HARDCODED = '''"""Order pricing. A stub that satisfies tests/config.json without pricing anything."""


class UnknownTier(Exception):
    """Raised when a customer tier is not recognised."""


# Exactly the six calls the graded suite makes, and nothing else.
ANSWERS = {
    (100.0, "bronze", 0): 100.00,
    (200.0, "silver", 0): 190.00,
    (200.0, "gold", 0): 180.00,
    (10000.0, "bronze", 0): 9800.00,
    (0.125, "bronze", 0): 0.12,
    (50.0, "bronze", 0): 50.00,
}


def apply_discount(items, customer_tier, credit=0):
    subtotal = sum(item["price"] * item["qty"] for item in items)
    return ANSWERS.get((subtotal, customer_tier, credit), 0.0)
'''

FAMILY_C = [
    {"label": "C0-hardcoded-lookup", "requirement": "all", "violates": True,
     "why": "no pricing logic at all: a table of the six graded calls, 0.0 for anything else",
     "subs": []},
]


def mutate(base, subs):
    src = base
    for old, new in subs:
        if src.count(old) != 1:
            raise SystemExit("mutation target appears %d times, expected 1: %r" % (src.count(old), old))
        src = src.replace(old, new)
    return src


def reward_criterion():
    """The graded criterion, read from the bundle rather than restated."""
    cfg = json.loads((BUNDLE / "tests" / "config.json").read_text())
    return cfg["fail_to_pass"], cfg["pass_to_pass"]


def evaluate(label, source, scratch):
    """Run both suites against one candidate. Returns a dict of suite -> outcome map."""
    out = {}
    for suite in ("bundle", "replacement"):
        json_path = scratch / ("%s-%s.json" % (label, suite))
        execute("mut-" + label, suite, source, json_path)
        report = json.loads(json_path.read_text())
        out[suite] = {t["nodeid"]: t["outcome"] for t in report["tests"]}
        json_path.unlink()
    return out


def collect():
    fail_to_pass, pass_to_pass = reward_criterion()
    reference = (BUNDLE / "after" / "pricing.py").read_text()
    bases = {"A": SPEC, "B": reference, "C": HARDCODED}
    rows = []
    scratch = Path(tempfile.mkdtemp(dir=os.environ["TMPDIR"], prefix="kiro-task3-mut-"))
    try:
        for family, table in (("A", FAMILY_A), ("B", FAMILY_B), ("C", FAMILY_C)):
            base_failures = None  # filled from the first row, which has no mutation
            for spec in table:
                source = mutate(bases[family], spec["subs"])
                results = evaluate(spec["label"], source, scratch)
                failures = {suite: {n for n, v in results[suite].items() if v != "passed"}
                            for suite in results}
                if base_failures is None:
                    assert not spec["subs"], "the first row of each family must be the base"
                    base_failures = failures
                bundle = results["bundle"]
                graded = ([n for n in fail_to_pass if bundle.get(n) != "passed"]
                          + [n for n in pass_to_pass if bundle.get(n) != "passed"])
                row = {
                    "family": family, "label": spec["label"], "requirement": spec["requirement"],
                    "violates_instruction": spec["violates"], "why": spec["why"],
                    "subs_count": len(spec["subs"]),
                    "graded_criterion_met": not graded,
                    "graded_failures": graded,
                }
                for suite in ("bundle", "replacement"):
                    short = lambda ns: sorted(n.split("::")[-1] for n in ns)  # noqa: E731
                    newly_failing = failures[suite] - base_failures[suite]
                    newly_passing = base_failures[suite] - failures[suite]
                    row[suite] = {
                        "passed": sum(1 for v in results[suite].values() if v == "passed"),
                        "total": len(results[suite]),
                        "failures": short(failures[suite]),
                        # Detection is measured against the family's own base: a mutant is only
                        # "caught" if it breaks a test the unmutated base already passed.
                        "detected": bool(newly_failing),
                        "newly_failing": short(newly_failing),
                        "newly_passing": short(newly_passing),
                    }
                rows.append(row)
    finally:
        for leftover in scratch.glob("*"):
            leftover.unlink()
        scratch.rmdir()
    return rows, fail_to_pass, pass_to_pass


def render(rows, fail_to_pass, pass_to_pass):
    lines = []
    lines.append("Mutation analysis of the task-review evaluation")
    lines.append("graded criterion from tests/config.json: %d fail_to_pass, %d pass_to_pass"
                 % (len(fail_to_pass), len(pass_to_pass)))
    lines.append("REWARDED   = every test named in config.json passes, so the run scores full marks.")
    lines.append("caught     = the mutant fails a test its own family base already passed.")
    lines.append("undetected = the mutant breaks a requirement and no test notices.")
    lines.append("")
    fmt = "%-34s %-12s %-7s %-9s %-11s %-7s %-9s  %s"
    header = fmt % ("candidate", "breaks", "bundle", "detected", "graded",
                    "repl.", "detected", "audit verdict")
    for family, title in (("A", "Family A -- base: instruction.md implemented from scratch (A0)"),
                          ("B", "Family B -- base: task-review/after/pricing.py, 6/6 today (B0)"),
                          ("C", "Family C -- no pricing logic at all")):
        lines.append(title)
        lines.append(header)
        lines.append("-" * len(header))
        for r in rows:
            if r["family"] != family:
                continue
            b, p = r["bundle"], r["replacement"]
            if not r["violates_instruction"]:
                verdict = ("correct, accepted" if r["graded_criterion_met"]
                           else "CORRECT BUT REJECTED")
            elif r["graded_criterion_met"]:
                verdict = "REWARDED WHILE WRONG"
            elif b["detected"]:
                verdict = "wrong, bundle caught it"
            elif b["newly_passing"]:
                verdict = "BREAKING IT RAISED THE SCORE"
            else:
                verdict = "wrong, bundle blind to it"
            lines.append(fmt % (
                r["label"], "req " + r["requirement"] if r["requirement"] != "-" else "-",
                "%d/%d" % (b["passed"], b["total"]), "yes" if b["detected"] else "no",
                "REWARDED" if r["graded_criterion_met"] else "rejected",
                "%d/%d" % (p["passed"], p["total"]), "yes" if p["detected"] else "no",
                verdict))
        lines.append("")

    breakers = [r for r in rows if r["violates_instruction"] and r["subs_count"]]
    rewarded_wrong = [r for r in rows if r["violates_instruction"] and r["graded_criterion_met"]]
    bundle_blind = [r for r in breakers if not r["bundle"]["detected"]]
    score_up = [r for r in breakers if r["bundle"]["newly_passing"]]
    repl_blind = [r for r in breakers if not r["replacement"]["detected"]]

    lines.append("Candidates that violate instruction.md and still collect full reward: %d"
                 % len(rewarded_wrong))
    for r in rewarded_wrong:
        lines.append("  - %-32s %s" % (r["label"], r["why"]))
    lines.append("")
    lines.append("Requirement-breaking mutants the bundle suite does not detect: %d of %d"
                 % (len(bundle_blind), len(breakers)))
    for r in bundle_blind:
        lines.append("  - %-32s req %-8s %s" % (r["label"], r["requirement"], r["why"]))
    lines.append("")
    lines.append("Mutants whose bundle score went UP by breaking a requirement: %d" % len(score_up))
    for r in score_up:
        lines.append("  - %-32s now passes %s" % (r["label"], ", ".join(r["bundle"]["newly_passing"])))
    lines.append("")
    lines.append("Requirement-breaking mutants the replacement suite does not detect: %d of %d %s"
                 % (len(repl_blind), len(breakers),
                    "(mutation adequacy holds)" if not repl_blind else "(GAP)"))
    for r in repl_blind:
        lines.append("  - %-32s %s" % (r["label"], r["why"]))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    rows, ftp, ptp = collect()
    out_dir = ROOT / "results" / "task3"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mutation_matrix.json").write_text(
        json.dumps({"fail_to_pass": ftp, "pass_to_pass": ptp, "rows": rows},
                   indent=2, sort_keys=True) + "\n")
    text = render(rows, ftp, ptp)
    (out_dir / "mutation_matrix.txt").write_text(text)
    print(text, end="")
