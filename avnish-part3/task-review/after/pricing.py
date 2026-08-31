"""Order pricing. The reference solution submitted with this task."""


class UnknownTier(Exception):
    """Raised when a customer tier is not recognised."""


TIER_DISCOUNT = {"bronze": 0.0, "silver": 0.05, "gold": 0.10}
BULK_THRESHOLD = 10000
BULK_DISCOUNT = 0.02


def apply_discount(items, customer_tier, credit=0):
    if customer_tier not in TIER_DISCOUNT:
        raise UnknownTier(customer_tier)

    subtotal = sum(item["price"] * item["qty"] for item in items)
    total = subtotal * (1 - TIER_DISCOUNT[customer_tier])

    if total >= BULK_THRESHOLD:
        total = total * (1 - BULK_DISCOUNT)

    total = total - credit
    return round(total, 2)
