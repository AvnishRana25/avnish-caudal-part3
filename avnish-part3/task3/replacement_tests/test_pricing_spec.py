"""Replacement suite for the `task-review` pricing task, derived from instruction.md alone.

Every expected value below is computed from the clauses of ``task-review/instruction.md`` and the
arithmetic is written out in a comment beside it, so a reader can check each expectation against
the instruction without running anything. No expectation was read off ``after/pricing.py``; four of
these tests contradict that file, which is the audit's central finding.

Two deliberate choices:

* ``assert_total`` compares exact values at two decimal places and is agnostic about the numeric
  type returned. instruction.md fixes the value ("rounded to 2 decimal places") but never says
  whether the result is a ``float``, an ``int`` or a ``Decimal``, so the suite must not either.
* The rounding ties use 0.125, 2.125 and other sums of powers of two, which are represented
  exactly in binary floating point. A failure on those inputs is therefore a failure of rounding
  *mode* -- ties must go away from zero -- and cannot be waved away as float representation noise.

Runnable under real pytest, or under ``task3/run_suite.py`` in environments without it.
"""

from decimal import Decimal

import pytest

from pricing import UnknownTier, apply_discount


def order(price, qty=1):
    """One line item, per instruction.md: 'a list of dictionaries, each with a price and a qty'."""
    return [{"price": price, "qty": qty}]


def assert_total(actual, expected):
    """Assert `actual` is `expected` to the cent, whatever numeric type it arrives in.

    The second assertion tests the *value* -- a whole number of cents -- rather than how many
    digits the type happens to print. Decimal("0.1300") is 13 cents and passes; 89.991 is not and
    fails. A digit-counting check here would reject a correct submission, which is the same
    mistake this audit is examining in the bundle's own tests.
    """
    got = Decimal(str(actual))
    assert got == Decimal(expected), "expected %s, got %r" % (expected, actual)
    assert got % Decimal("0.01") == 0, (
        "requirement 5: expected a total rounded to a whole number of cents, got %r" % (actual,))


# --- Preamble: 'The subtotal is the sum of price * qty across all items.' -------------------


def test_subtotal_multiplies_price_by_quantity():
    # 2.50 x 4 = 10.00; bronze applies no discount.
    assert_total(apply_discount(order(2.50, qty=4), "bronze"), "10.00")


def test_subtotal_sums_every_line_item_in_the_order():
    # 2.50 x 4 = 10.00, plus 1.25 x 2 = 2.50, is 12.50.
    items = [{"price": 2.50, "qty": 4}, {"price": 1.25, "qty": 2}]
    assert_total(apply_discount(items, "bronze"), "12.50")


def test_an_order_with_no_items_totals_zero():
    # The sum of no line items is 0, and 0 survives every later step unchanged.
    assert_total(apply_discount([], "bronze"), "0.00")


# --- Requirement 1: tier discount -- bronze 0%, silver 5%, gold 10% -------------------------


def test_bronze_tier_receives_no_discount():
    # 100.00 x 1 = 100.00; bronze is 0%.
    assert_total(apply_discount(order(100.00), "bronze"), "100.00")


def test_silver_tier_receives_five_percent_off():
    # 200.00 less 5% is 190.00.
    assert_total(apply_discount(order(200.00), "silver"), "190.00")


def test_gold_tier_receives_ten_percent_off():
    # 200.00 less 10% is 180.00.
    assert_total(apply_discount(order(200.00), "gold"), "180.00")


# --- Requirement 2: a further 2% when the post-tier amount is MORE THAN 10,000 --------------
# 'An amount of exactly 10,000 does not qualify.'


def test_amount_above_the_bulk_threshold_receives_a_further_two_percent_off():
    # bronze leaves 12,000.00, which is more than 10,000, so less 2% is 11,760.00.
    assert_total(apply_discount(order(12000.00), "bronze"), "11760.00")


def test_amount_exactly_at_the_bulk_threshold_does_not_qualify():
    # bronze leaves exactly 10,000.00. 'An amount of exactly 10,000 does not qualify',
    # so the total stays 10,000.00 and must NOT be discounted to 9,800.00.
    assert_total(apply_discount(order(10000.00), "bronze"), "10000.00")


def test_amount_one_cent_above_the_bulk_threshold_qualifies():
    # bronze leaves 10,000.01, which is more than 10,000: less 2% is 9,800.0098 -> 9,800.01.
    assert_total(apply_discount(order(10000.01), "bronze"), "9800.01")


def test_amount_one_cent_below_the_bulk_threshold_does_not_qualify():
    # bronze leaves 9,999.99, which is not more than 10,000, so it is returned unchanged.
    assert_total(apply_discount(order(9999.99), "bronze"), "9999.99")


def test_bulk_threshold_is_measured_after_the_tier_discount():
    # Subtotal 11,000.00 is above 10,000, but requirement 2 tests 'the amount remaining after
    # the tier discount': gold leaves 9,900.00, which does not qualify. Total is 9,900.00.
    assert_total(apply_discount(order(11000.00), "gold"), "9900.00")


def test_bulk_discount_is_taken_from_the_post_tier_amount_not_the_subtotal():
    # silver leaves 10,070.00, which is more than 10,000, so less 2% of *that* is 9,868.60.
    # Deducting 2% of the 10,600.00 subtotal instead (212.00) would give 9,858.00.
    assert_total(apply_discount(order(10600.00), "silver"), "9868.60")


# --- Requirement 3: credit subtracted last, and the total never goes below 0.00 --------------


def test_credit_is_subtracted_after_the_tier_discount():
    # silver leaves 190.00; a 40.00 credit takes it to 150.00. Subtracting the credit first
    # would give (200.00 - 40.00) x 0.95 = 152.00.
    assert_total(apply_discount(order(200.00), "silver", credit=40.00), "150.00")


def test_credit_is_subtracted_after_the_bulk_discount():
    # bronze leaves 12,000.00, less 2% is 11,760.00; a 760.00 credit takes it to 11,000.00.
    # Subtracting the credit first would leave 11,240.00, less 2% = 11,015.20.
    assert_total(apply_discount(order(12000.00), "bronze", credit=760.00), "11000.00")


def test_credit_larger_than_the_total_returns_zero_not_a_negative_total():
    # bronze leaves 100.00 and the credit is 500.00. 'The returned total must never be below
    # 0.00, however large the credit is', so the answer is 0.00 and not -400.00.
    assert_total(apply_discount(order(100.00), "bronze", credit=500.00), "0.00")


def test_credit_exactly_equal_to_the_total_returns_zero():
    # bronze leaves 100.00 and the credit is 100.00: the boundary of requirement 3.
    assert_total(apply_discount(order(100.00), "bronze", credit=100.00), "0.00")


def test_credit_defaults_to_zero_when_not_supplied():
    # The signature in instruction.md is apply_discount(items, customer_tier, credit=0).
    assert_total(apply_discount(order(250.00), "silver"), "237.50")


# --- Requirement 4: an unrecognised customer_tier raises UnknownTier ------------------------


def test_unrecognised_tier_raises_unknown_tier():
    with pytest.raises(UnknownTier):
        apply_discount(order(100.00), "platinum")


def test_tier_names_are_matched_exactly_so_wrong_case_is_unrecognised():
    # instruction.md names the three recognised values as bronze, silver and gold; 'Gold' is
    # not one of them.
    with pytest.raises(UnknownTier):
        apply_discount(order(100.00), "Gold")


def test_a_missing_tier_raises_unknown_tier():
    with pytest.raises(UnknownTier):
        apply_discount(order(100.00), None)


# --- Requirement 5: 2 decimal places, halves away from zero ---------------------------------
# 'So a computed total of 0.125 is returned as 0.13, not 0.12.' The tie inputs below are exact
# in binary floating point, so only the rounding mode can decide them.


def test_a_half_cent_tie_rounds_away_from_zero():
    # instruction.md's own worked example: a computed total of 0.125 is returned as 0.13.
    assert_total(apply_discount(order(0.125), "bronze"), "0.13")


def test_a_half_cent_tie_rounds_away_from_zero_at_a_larger_magnitude():
    # 2.125 sits exactly halfway between 2.12 and 2.13, so it is returned as 2.13.
    assert_total(apply_discount(order(2.125), "bronze"), "2.13")


def test_a_third_decimal_below_a_half_rounds_down():
    # 0.124 is nearer 0.12 than 0.13, so no tie rule is involved.
    assert_total(apply_discount(order(0.124), "bronze"), "0.12")


def test_a_third_decimal_above_a_half_rounds_up():
    # 0.126 is nearer 0.13.
    assert_total(apply_discount(order(0.126), "bronze"), "0.13")


def test_a_total_with_a_third_decimal_is_rounded_after_the_tier_discount():
    # gold leaves 99.99 x 0.90 = 89.991, which is returned as 89.99.
    assert_total(apply_discount(order(99.99), "gold"), "89.99")
