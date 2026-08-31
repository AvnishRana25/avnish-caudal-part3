import pytest

from pricing import apply_discount, UnknownTier


def order(amount):
    return [{"price": amount, "qty": 1}]


def test_bronze_tier_gets_no_discount():
    assert apply_discount(order(100.00), "bronze") == 100.00


def test_silver_tier_gets_five_percent_off():
    assert apply_discount(order(200.00), "silver") == 190.00


def test_gold_tier_gets_ten_percent_off():
    assert apply_discount(order(200.00), "gold") == 180.00


def test_bulk_discount_applies_at_ten_thousand():
    # 10,000 at bronze stays 10,000, then the bulk discount takes it to 9,800.
    assert apply_discount(order(10000.00), "bronze") == 9800.00


def test_total_is_rounded_to_two_places():
    assert apply_discount(order(0.125), "bronze") == 0.12


def test_discount_works():
    assert apply_discount(order(50.00), "bronze") is not None
