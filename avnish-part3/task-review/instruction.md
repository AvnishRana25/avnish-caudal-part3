# Order totals with tiered discounts

`pricing.apply_discount(items, customer_tier, credit=0)` currently ignores the customer tier and
returns the plain subtotal. Make it compute the real order total.

`items` is a list of dictionaries, each with a `price` and a `qty`. The subtotal is the sum of
`price * qty` across all items.

The function must satisfy all five of the following:

1. **Tier discount.** Apply a percentage discount to the subtotal based on `customer_tier`:
   `bronze` gets 0%, `silver` gets 5%, `gold` gets 10%.

2. **Bulk discount.** If the amount remaining after the tier discount is **more than 10,000**,
   apply a further 2% discount to it. An amount of exactly 10,000 does not qualify.

3. **Promotional credit.** Subtract `credit` after all discounts have been applied. The returned
   total must never be below 0.00, however large the credit is.

4. **Unknown tier.** A `customer_tier` that is not one of the three recognised values raises
   `UnknownTier`.

5. **Rounding.** The returned total is rounded to 2 decimal places, with halves rounded away
   from zero. So a computed total of 0.125 is returned as 0.13, not 0.12.
