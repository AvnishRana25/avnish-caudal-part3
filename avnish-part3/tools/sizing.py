"""Recompute the forward-looking arithmetic of the Task 2 data order, and save it.

    PYTHONPATH=. python3 tools/sizing.py | tee results/task2/sizing.txt

`task2/analyse.py` derives everything that is a function of the probe log. This program covers what
is not: the *planned* quantities in `task2/DATA-ORDER.md` and `memo.md` §6-7 -- interval widths at
sample sizes nobody has collected yet, the item counts they imply, the cost roll-up, and the Wilson
upper bounds behind the regression gates. Those numbers are design arithmetic rather than
measurements, which is exactly why they are worth recomputing mechanically: a planning number that
nothing checks is the easiest kind to get wrong, and `tools/trace_numbers.py` can only vouch for a
report literal that some saved artefact contains.

Every identity in the order is asserted here, not merely printed, so a discrepancy fails the run.
The interval estimator is imported from `task2/harness.py` -- the same frozen `wilson` that produced
the measured intervals -- rather than reimplemented, so planned and measured intervals cannot drift
apart.

One convention, stated because it moves the third decimal: a rate at a given n is only observable at
an integer count, so a "hoped-for 0.90 at n = 93" is reported as the nearest achievable count,
84/93 = 0.9032, and the interval is that count's interval. Fractional successes would give a
slightly narrower interval that no run could produce.
"""

from __future__ import annotations

import sys
from decimal import Decimal, ROUND_HALF_UP

from task2.harness import wilson

RULE = "-" * 96


def head(text):
    print("\n" + text + "\n" + "=" * len(text))


def count_at(p, n):
    """The nearest achievable success count to rate `p` at sample size `n`."""
    return int(Decimal(repr(p * n)).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def interval_row(p, n, note=""):
    k = count_at(p, n)
    rate, lo, hi = wilson(k, n)
    print("  n = %-5d k = %-6d rate = %.4f   95%% CI [%.6f, %.6f]   half-width %.6f  %s"
          % (n, k, rate, lo, hi, (hi - lo) / 2.0, note))
    return lo, hi


def precision_on_the_post_fix_rate():
    """DATA-ORDER 3.2. The binding constraint is precision, not significance."""
    head("1. Evaluation size, from precision on the post-fix wrong-value rate (DATA-ORDER 3.2)")
    print("  The pre-fix rate is 280/280 = 1.000, so separating it from 0.10 needs n = 1.")
    print("  What binds: the 95% CI around a hoped-for 0.10 must exclude 0.20.\n")
    verdicts = {}
    for n in (40, 60, 80, 360):
        lo, hi = interval_row(0.10, n)
        verdicts[n] = hi < 0.20
        print("        excludes 0.20: %s" % ("yes" if hi < 0.20 else "NO"))
    assert not verdicts[40], "n = 40 must fail the 0.20 test"
    assert verdicts[80] and verdicts[360], "n = 80 and n = 360 must exclude 0.20"
    print("\n  => 40 items per cell; the interior-position arm is 3 bands x 3 interior")
    print("     quintiles x 40 = %d items, past the %d the interval requires."
          % (3 * 3 * 40, 80))
    assert 3 * 3 * 40 == 360


def per_class_hold_rate():
    """DATA-ORDER 3.2. Four second-turn items per episode, not two, and why."""
    head("2. Second-turn split: per-intent-class hold rate (DATA-ORDER 3.2)")
    print("  6 paraphrase intent classes; the per-class subsample carries its own interval.")
    print("  Floor to clear: 0.80.\n")
    for n, note in ((47, "2 items/episode -> 560/2/6"), (93, "4 items/episode -> 560/4... see below"),
                    (120, "the metric target in memo.md 7")):
        lo, hi = interval_row(0.90, n, note)
        print("        clears a 0.80 floor: %s" % ("yes" if lo > 0.80 else "NO"))
    assert wilson(count_at(0.90, 47), 47)[1] < 0.80 < wilson(count_at(0.90, 93), 93)[1], (
        "the 47-vs-93 comparison is the whole reason for four items per episode")
    print("\n  => 4 second-turn items per episode: 560 / 6 classes = %.2f, i.e. 93 per class."
          % (560 / 6.0))


def regression_gates():
    """DATA-ORDER 10 and memo.md 7. Four gates are a measured bound; two are policy caps."""
    head("3. Regression gates: Wilson upper bound at zero observed failures (DATA-ORDER 10)")
    gates = ((120, 0.031, "spurious revision after a neutral follow-up / JSON key set"),
             (160, 0.023, "retrieval at the middle of short lists (k <= 5)"),
             (200, 0.019, "enumeration on the passing cells (N <= 5)"),
             (280, None, "over-abstention on answerable items -- policy cap 0.05 instead"),
             (560, 0.007, "retrieval at the ends of long lists"))
    for n, gate, what in gates:
        _, _, hi = wilson(0, n)
        shown = "gate <= %.3f" % gate if gate is not None else "gate <= 0.05 (policy cap)"
        print("  0/%-4d  Wilson upper bound %.6f   %-28s %s" % (n, hi, shown, what))
        if gate is not None:
            assert round(hi, 3) == gate, "gate %s no longer matches its bound %.6f" % (gate, hi)
    print("\n  The two 0.05 caps are deliberately looser than their bounds (%.6f and %.6f):"
          % (wilson(0, 280)[2], wilson(0, 120)[2]))
    print("  they sit on behaviours the order is intentionally changing.")


def item_counts():
    """DATA-ORDER 3.2-3.3. Every line of both blocks, closed by assertion."""
    head("4. Item counts (DATA-ORDER 3.2 eval, 3.3 training)")
    cells = 3 * 5 + 3 + 3
    assert cells == 21, cells
    print("  cells: 3 length bands x 5 position quintiles + 3 absent-key + 3 ambiguous = %d" % cells)

    first_eval, second_eval = cells * 40, 140 * 4
    print("  eval  first-turn   %2d cells x 40           = %5d" % (cells, first_eval))
    print("        second-turn  140 episodes x 4        = %5d" % second_eval)
    print("        total                                = %5d items in 140 episodes"
          % (first_eval + second_eval))
    assert (first_eval, second_eval, first_eval + second_eval) == (840, 560, 1400)

    episodes = (200 + 100) * 3
    first_train = episodes * 6
    answerable = 600 * 5 + 300 * 4
    absent, ambiguous = episodes * 1, 300 * 1
    second_train = episodes * 2
    print("\n  train episodes  (200 type-A + 100 type-B) x 3 bands = %5d" % episodes)
    print("        first-turn   %3d x 6                  = %5d" % (episodes, first_train))
    print("           answerable  600 x 5 + 300 x 4      = %5d" % answerable)
    print("           absent-key  %3d x 1                = %5d" % (episodes, absent))
    print("           ambiguous   300 x 1                = %5d" % ambiguous)
    print("        second-turn  %3d x 2                  = %5d" % (episodes, second_train))
    print("        total annotated items                 = %5d" % (first_train + second_train))
    assert answerable + absent + ambiguous == first_train == 5400
    assert first_train + second_train == 7200
    per_cell = 200 + int(100 * 4 / 5)
    assert per_cell == 280 and 15 * per_cell == answerable
    print("\n  answerable items per (band x quintile) cell: 200 from A + 100 x 4/5 from B = %d;"
          % per_cell)
    print("  15 such cells x %d = %d, closing against the answerable line above."
          % (per_cell, 15 * per_cell))


def cost_and_calendar():
    """DATA-ORDER 3.5. Rates are the assumption; the arithmetic is not."""
    head("5. Annotation cost and calendar (DATA-ORDER 3.5)")
    rows = (("training first-turn   5,400 x 1.5 min", 5400 * 1.5),
            ("training second-turn  1,800 x 3.0 min", 1800 * 3.0),
            ("eval, double-annotated (840x1.5 + 560x3) x 2", (840 * 1.5 + 560 * 3) * 2),
            ("adjudication, 8% of 1,400 eval: 112 x 6 min", round(0.08 * 1400) * 6),
            ("training audit, 5% of 7,200: 360 x 2 min", round(0.05 * 7200) * 2))
    minutes = 0.0
    for label, mins in rows:
        minutes += mins
        print("  %-46s = %6.0f min = %5.1f h" % (label, mins, mins / 60.0))
    hours = minutes / 60.0
    loaded = hours * 1.2
    print("  %-46s   %6s   %5.1f h" % ("subtotal", "", hours))
    print("  %-46s   %6s   %5.1f h" % ("+20% onboarding, guidelines, QA", "", loaded))
    assert round(hours) == 346 and round(loaded) == 415, (hours, loaded)
    print("\n  at $28/h blended: $%s  ->  quoted as $12-15k with document sourcing"
          % format(round(loaded * 28), ","))
    weeks = loaded / (4 * 30.0)
    print("  a pod of 4 at 30 productive h/week: %.2f weeks of annotation + 1 week of pilot"
          % weeks)
    print("  and guideline iteration = %.1f weeks calendar" % (round(weeks * 2) / 2.0 + 1))
    assert round(weeks * 2) / 2.0 + 1 == 4.5, weeks


def preference_pairs():
    """DATA-ORDER 7. The rejected side is free because the current model is deterministic."""
    head("6. Preference pairs, stage 2 (DATA-ORDER 7)")
    wrong_first_turn = 3000
    held = int(1800 * 0.75)
    corrected = int(1800 * 0.25)
    print("  ungrounded assertion vs abstention   ~%4d  (answerable + absent items the current"
          % wrong_first_turn)
    print("                                              model gets wrong -- an estimate)")
    print("  held vs retracted                    %5d  (1,800 second-turn x 75%% turn-1 correct)"
          % held)
    print("  evidence-based vs string-mutated      %4d  (1,800 second-turn x 25%% turn-1 wrong)"
          % corrected)
    print("  %-36s ~%4d" % ("total", wrong_first_turn + held + corrected))
    assert held + corrected == 1800 and wrong_first_turn + held + corrected == 4800


def main():
    print("Task 2 data order -- planned quantities, recomputed from tools/sizing.py")
    print("Intervals use the frozen `wilson` from task2/harness.py. Identities are asserted, not")
    print("printed: this program exits non-zero if any line of the order stops closing.")
    print(RULE)
    precision_on_the_post_fix_rate()
    per_class_hold_rate()
    regression_gates()
    item_counts()
    cost_and_calendar()
    preference_pairs()
    print("\n" + RULE)
    print("all identities closed")
    return 0


if __name__ == "__main__":
    sys.exit(main())



