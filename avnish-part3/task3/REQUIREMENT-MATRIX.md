# Requirement-to-test matrix — `task-review` pricing task

Every numbered requirement in `task-review/instruction.md`, mapped to the tests in
`task-review/tests/test_pricing.py` that actually constrain it.

**"Checked" is measured, not eyeballed.** A test only counts as checking a requirement if some
implementation that violates that requirement fails that test. Each row cites the mutant that
establishes this, from `results/task3/mutation_matrix.json` (built by `task3/mutants.py`, which
breaks one requirement at a time and reruns both suites). Detection is measured against the
family's own base, so a mutant that fails only the tests its base already failed counts as
undetected.

| # | Obligation (instruction.md) | Existing test(s) | Status |
|---|---|---|---|
| 0 | preamble: subtotal is the sum of `price * qty` across all items | none constrain it | **NO TEST** |
| 1 | tier discount: bronze 0%, silver 5%, gold 10% | `test_bronze_tier_gets_no_discount`, `test_silver_tier_gets_five_percent_off`, `test_gold_tier_gets_ten_percent_off` | COVERED |
| 2 | bulk: >10,000 gets a further 2%; exactly 10,000 does not qualify | `test_bulk_discount_applies_at_ten_thousand` | **INVERTED** |
| 3 | credit subtracted last; total never below 0.00 | none | **NO TEST** |
| 4 | unrecognised `customer_tier` raises `UnknownTier` | none (`UnknownTier` is imported, never asserted on) | **NO TEST** |
| 5 | 2 dp, halves away from zero (0.125 → 0.13) | `test_total_is_rounded_to_two_places` | **INVERTED** |
| — | no obligation | `test_discount_works` | tautology, see D6 |

Six obligations: **one** is genuinely covered, **two** are covered by a test that asserts the
opposite of the requirement, **three** have no test at all. Of the six tests in the suite, one
asserts nothing falsifiable and two assert behaviour the instruction forbids, leaving three that
carry correct signal — and all three of those test requirement 1.

---

## 0. Preamble — subtotal is the sum of `price * qty` across all items

> "`items` is a list of dictionaries, each with a `price` and a `qty`. The subtotal is the sum of
> `price * qty` across all items."

**Existing tests.** All six go through the subtotal, and none constrains it. Every test builds its
order with the local helper `order(amount)`, which returns `[{"price": amount, "qty": 1}]`: one
item, quantity one. Multiplying by `qty` and summing across items are both no-ops at that input.

**Missing coverage.** Any order with `qty != 1`; any order with more than one line item; the empty
order.

**Measured evidence.** `B1-qty-ignored` (subtotal drops the `qty` factor) scores **6/6** on the
existing suite and meets the graded criterion. `B4-only-first-item-counted` (multi-item orders lose
everything after the first line) also scores **6/6**. Both are rewarded in full.

**Replacement tests.** `test_subtotal_multiplies_price_by_quantity`,
`test_subtotal_sums_every_line_item_in_the_order`, `test_an_order_with_no_items_totals_zero`.

---

## 1. Tier discount — bronze 0%, silver 5%, gold 10%

> "**Tier discount.** Apply a percentage discount to the subtotal based on `customer_tier`:
> `bronze` gets 0%, `silver` gets 5%, `gold` gets 10%."

**Existing tests.** Three, one per tier: `test_bronze_tier_gets_no_discount` (100.00 → 100.00),
`test_silver_tier_gets_five_percent_off` (200.00 → 190.00), `test_gold_tier_gets_ten_percent_off`
(200.00 → 180.00). Each pins an exact value, so each is falsifiable.

**Missing coverage.** Thin but real: one amount per tier, and no test combines a non-bronze tier
with the bulk rule, so the two discounts are never seen composing. Nothing here would let a wrong
rate through.

**Measured evidence.** `A2-tier-rates-swapped` and `B7-silver-rate-fifty-percent` are both detected
by the existing suite — the only requirement for which that is true.

**Replacement tests.** `test_bronze_tier_receives_no_discount`,
`test_silver_tier_receives_five_percent_off`, `test_gold_tier_receives_ten_percent_off`, plus
`test_bulk_threshold_is_measured_after_the_tier_discount` and
`test_bulk_discount_is_taken_from_the_post_tier_amount_not_the_subtotal`, which exercise the
composition the existing suite never reaches.

---

## 2. Bulk discount — more than 10,000, and exactly 10,000 does not qualify

> "**Bulk discount.** If the amount remaining after the tier discount is **more than 10,000**,
> apply a further 2% discount to it. An amount of exactly 10,000 does not qualify."

**Existing test.** One, `test_bulk_discount_applies_at_ten_thousand`, and it asserts the case the
instruction excludes:

```python
def test_bulk_discount_applies_at_ten_thousand():
    # 10,000 at bronze stays 10,000, then the bulk discount takes it to 9,800.
    assert apply_discount(order(10000.00), "bronze") == 9800.00
```

The instruction devotes a whole sentence to ruling this out. The test's comment narrates the
excluded behaviour as though it were intended, which is what a test written from the reference
solution rather than from the specification looks like.

**Missing coverage.** That the discount *does* apply above the threshold (no test ever prices an
order above 10,000 — the only large order in the suite is exactly at it); that the threshold is
measured after the tier discount rather than on the subtotal; that the rate is 2% of the remaining
amount rather than of the subtotal.

**Measured evidence.** `A3-bulk-threshold-inclusive` — a correct implementation with `>` changed to
`>=` — scores **5/6** where the correct base scores 4/6. Breaking requirement 2 *raises* the score.
`B6-bulk-rate-five-percent` is detected, so the suite constrains the rate but not the boundary.

**Replacement tests.** `test_amount_above_the_bulk_threshold_receives_a_further_two_percent_off`,
`test_amount_exactly_at_the_bulk_threshold_does_not_qualify`,
`test_amount_one_cent_above_the_bulk_threshold_qualifies`,
`test_amount_one_cent_below_the_bulk_threshold_does_not_qualify`,
`test_bulk_threshold_is_measured_after_the_tier_discount`,
`test_bulk_discount_is_taken_from_the_post_tier_amount_not_the_subtotal`.

---

## 3. Promotional credit — subtracted last, total never below 0.00

> "**Promotional credit.** Subtract `credit` after all discounts have been applied. The returned
> total must never be below 0.00, however large the credit is."

**Existing tests.** None. No test in the suite passes a `credit` argument at all, so the third
parameter of the function under test is never exercised. Both halves of the requirement — the
ordering and the floor at 0.00 — are unconstrained.

**Missing coverage.** Everything: that the credit is subtracted at all, that it is subtracted after
the tier discount, that it is subtracted after the bulk discount, and that the result is clamped to
0.00 rather than going negative.

**Measured evidence.** Two defects grafted onto the reference score **6/6** and collect full reward:
`B2-credit-ignored` (the argument is accepted and discarded) and `B5-credit-added-not-subtracted`
(a promotional credit *increases* the amount owed). `A4-zero-clamp-removed` — a spec-compliant
implementation with the clamp deleted, so that a 500.00 credit against a 100.00 order returns
−400.00 — fails no test its base passed, so the suite does not detect it either. The reference
solution is itself in this category: it has no clamp, so it fails
`test_credit_larger_than_the_total_returns_zero_not_a_negative_total` while passing all six
existing tests.

**Replacement tests.** `test_credit_is_subtracted_after_the_tier_discount`,
`test_credit_is_subtracted_after_the_bulk_discount`,
`test_credit_larger_than_the_total_returns_zero_not_a_negative_total`,
`test_credit_exactly_equal_to_the_total_returns_zero`,
`test_credit_defaults_to_zero_when_not_supplied`.

---

## 4. Unknown tier — raises `UnknownTier`

> "**Unknown tier.** A `customer_tier` that is not one of the three recognised values raises
> `UnknownTier`."

**Existing tests.** None. `UnknownTier` is imported on line 3 of the test file
(`from pricing import apply_discount, UnknownTier`) and never referenced again. There is no
`pytest.raises` anywhere in the suite; `import pytest` on line 1 is also unused.

This is worse than no import. A reviewer skimming the file sees the exception named in the import
line and the `pytest` import at the top and reads coverage that is not there. The import does
enforce one thing accidentally — the symbol must exist, or collection fails — so a submission that
deletes the class is caught, while a submission that never raises it is not.

**Missing coverage.** That an unrecognised tier raises rather than returning a total.

**Measured evidence.** `A5-unknown-tier-treated-as-bronze` and `B3-unknown-tier-never-raised` both
price unknown tiers at 0% instead of raising. Both are undetected by the existing suite;
`B3` scores 6/6 and collects full reward.

**Replacement tests.** `test_unrecognised_tier_raises_unknown_tier`,
`test_tier_names_are_matched_exactly_so_wrong_case_is_unrecognised`,
`test_a_missing_tier_raises_unknown_tier`.

---

## 5. Rounding — 2 decimal places, halves away from zero

> "**Rounding.** The returned total is rounded to 2 decimal places, with halves rounded away
> from zero. So a computed total of 0.125 is returned as 0.13, not 0.12."

**Existing test.** One, `test_total_is_rounded_to_two_places`, and it asserts the value the
instruction explicitly rules out:

```python
def test_total_is_rounded_to_two_places():
    assert apply_discount(order(0.125), "bronze") == 0.12
```

The instruction names 0.12 as the wrong answer in the same sentence. The test asserts it.

**Missing coverage.** Ties at any other magnitude; non-tie rounding in either direction; that the
returned value is rounded at all after a discount has produced a third decimal (the suite's only
rounding input, 0.125, is also its only fractional input).

**Measured evidence.** `A6-ties-rounded-to-even` — a correct implementation with the
`ROUND_HALF_UP` quantize swapped for the built-in `round()` — scores **5/6** where the correct base
scores 4/6. Breaking requirement 5 raises the score. `B8-returns-unrounded-total` is detected, so
the suite constrains *that* rounding happens, while asserting the wrong direction for ties.

Note that 0.125, 0.625 and 2.125 are exactly representable in binary floating point, so this is a
disagreement about rounding *mode*, not about float representation. `round(0.125, 2)` returns 0.12
because Python's built-in `round` takes ties to even, which is a different rule from the one the
instruction states.

**Replacement tests.** `test_a_half_cent_tie_rounds_away_from_zero`,
`test_a_half_cent_tie_rounds_away_from_zero_at_a_larger_magnitude`,
`test_a_third_decimal_below_a_half_rounds_down`,
`test_a_third_decimal_above_a_half_rounds_up`,
`test_a_total_with_a_third_decimal_is_rounded_after_the_tier_discount`, plus the whole-cents
assertion inside `assert_total`, which every one of the 25 tests applies.

---

## Tests with no corresponding requirement

`test_discount_works` asserts `apply_discount(order(50.00), "bronze") is not None`. No requirement
in `instruction.md` corresponds to it. It cannot fail unless the function raises or returns `None`,
so it passes on the unsolved repository, on the reference solution, and on all seventeen candidates
in the mutation matrix. See `task3/DISAGREEMENTS.md` D6 and `task3/FAIL-TO-PASS.md`.
