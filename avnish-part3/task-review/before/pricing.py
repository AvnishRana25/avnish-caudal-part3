"""Order pricing. The repository as the agent finds it."""


class UnknownTier(Exception):
    """Raised when a customer tier is not recognised."""


TIER_DISCOUNT = {"bronze": 0.0, "silver": 0.05, "gold": 0.10}


def apply_discount(items, customer_tier, credit=0):
    subtotal = sum(item["price"] * item["qty"] for item in items)
    return round(subtotal, 2)
