# Task 3 — review: the `task-review` pricing task

**Verdict: do not ship.** Three defects, each measured, each sufficient on its own. (1) The reference
solution violates three of the six obligations in `instruction.md` — it fails **4 of 25** tests
derived from that document alone. (2) Two of the six graded tests assert values the instruction names
as wrong, so a fully spec-compliant implementation scores **4/6 and is rejected**, while the two
single-line edits that break requirements 2 and 5 each raise it to **5/6**. (3) The criterion is
satisfiable without the feature: a 21-line lookup table of the six graded calls scores **6/6**. All
nine disagreements are inside the bundle and repairable in five local edits (§9), well under a day.

**Provenance.** `task-review/` is read-only in this assessment and was not modified. Every number
below comes from `results/task3/`. The bundle's own `run.sh` cannot execute here (D8, D9), so both
suites were run by a pytest-free staged executor, `task3/run_suite.py` + `task3/_exec_suite.py`, whose
behaviour is pinned by **13 negative controls** in [`task3/tests/test_tooling.py`](task3/tests/test_tooling.py),
all passing. Artefacts carry no timestamps and paths are scrubbed, so reruns are byte-identical and
`./task3/reproduce.sh` checks all ten against `results/task3/artefacts.sha256`. Working detail:
[`task3/REQUIREMENT-MATRIX.md`](task3/REQUIREMENT-MATRIX.md),
[`task3/DISAGREEMENTS.md`](task3/DISAGREEMENTS.md),
[`task3/FAIL-TO-PASS.md`](task3/FAIL-TO-PASS.md), [`task3/RESULTS.md`](task3/RESULTS.md).

```bash
./task3/reproduce.sh
```

## 1. Requirement-to-test map

"Checked" is measured, not eyeballed: a test counts as constraining a requirement only if some
implementation that violates that requirement fails that test. Each status is established by a mutant
from `results/task3/mutation_matrix.json` that breaks exactly that one requirement, measured against
its own family base.

| # | Obligation in `instruction.md` | Existing test(s) | Status | Mutant that establishes it |
|---|---|---|---|---|
| 0 | preamble: subtotal is Σ `price × qty` over all items | none | **NO TEST** | `B1-qty-ignored` 6/6, `B4-only-first-item-counted` 6/6 |
| 1 | tier: bronze 0%, silver 5%, gold 10% | `..._bronze_...`, `..._silver_...`, `..._gold_...` | COVERED | `A2-tier-rates-swapped` 2/6, `B7-silver-rate-fifty-percent` 5/6 — both caught |
| 2 | bulk: >10,000 gets a further 2%; exactly 10,000 does not | `test_bulk_discount_applies_at_ten_thousand` | **INVERTED** | `A3-bulk-threshold-inclusive` **5/6 vs base 4/6** |
| 3 | credit subtracted last; total never below 0.00 | none | **NO TEST** | `B2-credit-ignored` 6/6, `B5-credit-added-not-subtracted` 6/6 |
| 4 | unrecognised `customer_tier` raises `UnknownTier` | none — imported, never asserted on | **NO TEST** | `B3-unknown-tier-never-raised` 6/6 |
| 5 | 2 dp, halves away from zero (0.125 → 0.13) | `test_total_is_rounded_to_two_places` | **INVERTED** | `A6-ties-rounded-to-even` **5/6 vs base 4/6** |
| — | no obligation | `test_discount_works` (`is not None`) | tautology | passes on all 17 candidates |

**Of six obligations, one is genuinely tested, two are tested backwards, and three are untested.** Of
the six tests, one asserts nothing falsifiable and two assert behaviour the instruction forbids,
leaving three that carry correct signal — and all three test requirement 1. The suite's whole fixture
is `order(amount) → [{"price": amount, "qty": 1}]`, so requirement 0 is unconstrained by
construction: at one item with `qty=1`, both the multiplication and the summation are no-ops.

## 2. Every meaningful disagreement

Nine, between `instruction.md`, `tests/`, and `after/pricing.py`. Full five-part treatment of each —
what the instruction requires, what the test checks, what the reference does, which component is
wrong, why — in [`task3/DISAGREEMENTS.md`](task3/DISAGREEMENTS.md).

| ID | Subject | Instruction | Test | Reference | Wrong component |
|----|---------|-------------|------|-----------|-----------------|
| D1 | bulk discount at exactly 10,000 | excluded | asserts it applies | applies it (`>=`) | **test + reference** |
| D2 | rounding of a half cent | 0.125 → 0.13 | asserts 0.12 | returns 0.12 | **test + reference** |
| D3 | credit larger than the total | clamp at 0.00 | silent | returns a negative total | **reference + test (omission)** |
| D4 | unknown tier raises | required | imports the symbol, asserts nothing | correct | **test** |
| D5 | subtotal over items and quantities | Σ `price × qty` | single item, `qty=1` only | correct | **test** |
| D6 | `test_discount_works` | no such requirement | `is not None` | satisfies it trivially | **test** |
| D7 | the one sound pass-in-both test | requirement 1 | correct assertion | correct | **`config.json`** (in neither list) |
| D8 | `run.sh` scratch directory | n/a | n/a | n/a | **harness** |
| D9 | runner named but not pinned | n/a | `import pytest` unused | n/a | **harness + test** |

`instruction.md` is the only one of the three artefacts that is internally consistent, and every
disagreement resolves in its favour: where a rule has an edge, the instruction names the edge and
works the example — *"An amount of exactly 10,000 does not qualify"*, *"must never be below 0.00,
however large the credit is"*, *"0.125 is returned as 0.13, not 0.12"*. **Both of the contradicted
requirements are contradicted in exactly the way `after/pricing.py` behaves**, which is the signature
of tests written by running the implementation and recording what it returned. The bulk test's comment
even narrates the excluded behaviour as though it were the requirement.

D3 is the one requirement where instruction and reference disagree with no test taking sides, so it is
invisible to anyone who only runs the suite: the reference scores 6/6 while
`apply_discount(order(100.00), "bronze", credit=500.00)` returns **−400.0**.

D8 and D9 are harness defects and are supporting rather than decisive. `run.sh` uses `set -u` without
`-e` and never checks `mktemp`, so a failed `mktemp` leaves `WORK` assigned to the empty string and the
script continues: it attempts `cp … /pricing.py` into the filesystem root, `cd ""` succeeds without
moving, `PYTHONPATH=""` falls back to the current directory, and `rm -rf ""` exits 0 having cleaned up
nothing. On a host where the root is writable the run would silently grade whichever `pricing.py` sits
in the working directory instead of the staged copy, with `before` and `after` no longer isolated.
Both `cd ""` and `rm -rf ""` were confirmed by direct probe. Independently, the script exits **1**
whether pytest reported failures, pytest was absent, or the scratch directory was never created — so a
grader reading the exit status cannot distinguish "the submission is wrong" from "the harness never
ran", and the oracle run returns the same 1 as a failing submission. `config.json` declares
`"runner": "pytest"` with no version and the bundle ships no requirements file, so its own oracle run
is not reproducible from the bundle alone; in this environment `python3 -m pytest` reports
`No module named pytest` and the bundle cannot execute a single test.

## 3. Fail-to-pass analysis

`config.json` lists five `fail_to_pass` entries and an empty `pass_to_pass`. Roles established by
running the suite against both versions (`results/task3/raw/bundle-{before,after}.json`), not by
reading the list.

| Test | `before` | `after` | Declared | Actual role | Verdict |
|------|----------|---------|----------|-------------|---------|
| `test_bronze_tier_gets_no_discount` | **pass** | pass | *neither list* | regression test | **omitted from grading** |
| `test_silver_tier_gets_five_percent_off` | fail | pass | fail_to_pass | fail → pass | transitions, correct |
| `test_gold_tier_gets_ten_percent_off` | fail | pass | fail_to_pass | fail → pass | transitions, correct |
| `test_bulk_discount_applies_at_ten_thousand` | fail | pass | fail_to_pass | fail → pass | **transitions, rewards a violation** |
| `test_total_is_rounded_to_two_places` | **pass** | pass | fail_to_pass | pass → pass | **cannot transition** |
| `test_discount_works` | **pass** | pass | fail_to_pass | pass → pass | **cannot transition** |

**Of five graded entries, three transition, two cannot, and one of the three that transitions demands
behaviour the instruction forbids — leaving two load-bearing correct clauses, both testing requirement
1.** The two clean entries are also the only ones with mutation support: `A2-tier-rates-swapped` and
`B7-silver-rate-fifty-percent` are the only requirement-breaking candidates the bundle suite detects.

The two non-transitions fail differently. `test_total_is_rounded_to_two_places` passes on `before`
because `before/pricing.py` returns `round(sum(price × qty), 2)` and `round(0.125, 2)` is `0.12` under
ties-to-even — so its listing is a claim that it fails there, and that claim is false. Two defects
compound: it asserts the value the instruction names as wrong *and* it is listed as a transition it
cannot make. Fixing only the list would leave a `pass_to_pass` entry enforcing a spec violation; fixing
only the assertion turns it into a real transition, since `before` returns 0.12 and requirement 5
demands 0.13. Fix the assertion and keep it in `fail_to_pass`. `test_discount_works` is not falsifiable
at all — it passes on `before`, on `after`, and on all 17 mutation candidates — so it is a clause
satisfied before any work starts, and it should be deleted rather than relisted.

Both point at the same process gap: the lists were written by hand from the test names. A single
`run.sh before`, checking that every `fail_to_pass` entry appears among the failures, would have caught
both.

## 4. Pass-to-pass interpretation

`pass_to_pass` is empty, and the suite's one legitimate candidate for it —
`test_bronze_tier_gets_no_discount`, which passes on both versions and asserts a real requirement — is
in neither list, so it does not participate in grading at all (D7). A submission may therefore return
the wrong total for every bronze order and still collect full reward.

`fail_to_pass` measures that the new behaviour arrived; `pass_to_pass` measures that nothing else left.
Without the second, the criterion is a conjunction of *improvements* with no conservation term, and
reward is monotone in "make these five assertions true" with nothing charged for breaking anything
else. **Measured, that is exactly what happens.** `C0-hardcoded-lookup` is a 21-line module: a
dictionary keyed on `(subtotal, tier, credit)` holding the six graded calls, `0.0` otherwise. No tier
table, no threshold comparison, no rounding, no credit arithmetic. It scores **6/6** on the bundle
suite and meets the graded criterion in full; it scores **6/25** on the replacement suite. That is the
reward floor of the task as configured — the minimum work that collects the maximum reward is
memorising the answer key — and an empty `pass_to_pass` is what makes it viable, because a lookup table
breaks everything *not* in the graded set and pays nothing for it.

An empty `pass_to_pass` therefore means three things here at once: no regression protection; strong
evidence the suite was never run against `before` (which is what would have surfaced the three
pass-in-both tests as candidates); and no penalty term to bound the exploit above.

## 5. Before/after results — both suites, both versions

| Suite | `before` | `after` (the reference solution) |
|---|---|---|
| bundle, `task-review/tests/` (6 tests) | 3 passed, 3 failed | **6 passed, 0 failed** |
| replacement, 25 tests from `instruction.md` | 8 passed, 17 failed | **21 passed, 4 failed** |

Per test on the bundle suite: `test_silver_tier_gets_five_percent_off`,
`test_gold_tier_gets_ten_percent_off` and `test_bulk_discount_applies_at_ten_thousand` fail on `before`
and pass on `after`; `test_bronze_tier_gets_no_discount`, `test_total_is_rounded_to_two_places` and
`test_discount_works` pass on both. Raw records: `results/task3/raw/bundle-{before,after}.{json,txt}`
and `results/task3/raw/replacement-{before,after}.{json,txt}`.

The oracle run is green, and that is the entire basis on which this task would ship. The green run
carries no information about correctness here, because two of the six tests were written to match the
reference rather than the specification.

The 8 replacement tests that pass on the *unsolved* repository are the ones it satisfies by accident,
since returning the plain subtotal is the right answer for bronze, for a `qty`-weighted sum, at or below
the bulk threshold, and for non-tie rounding: `test_subtotal_multiplies_price_by_quantity`,
`test_subtotal_sums_every_line_item_in_the_order`, `test_an_order_with_no_items_totals_zero`,
`test_bronze_tier_receives_no_discount`, `test_amount_exactly_at_the_bulk_threshold_does_not_qualify`,
`test_amount_one_cent_below_the_bulk_threshold_does_not_qualify`,
`test_a_third_decimal_below_a_half_rounds_down`, `test_a_third_decimal_above_a_half_rounds_up`. Once the
reference is repaired (§9 step 1, after which it passes 25/25) those 8 are the mechanically generated
`pass_to_pass` list — **8 regression clauses where the bundle has 0** — and the other 17 the
`fail_to_pass` list, where the bundle has 3 transitions of which 2 are correct.

## 6. The replacement tests

[`task3/replacement_tests/test_pricing_spec.py`](task3/replacement_tests/test_pricing_spec.py): 25
tests derived from `instruction.md` alone, one or more per numbered requirement plus the subtotal
preamble, each carrying the arithmetic behind its expected value in a comment, and each routed through a
shared `assert_total` helper that also asserts the result is a whole number of cents. They are staged
against each version's `pricing.py` in a scratch directory, so neither version is edited in place. Per
obligation: 3 tests on the subtotal, 3 on the tier rates, 6 on the bulk threshold and its boundaries —
two of which also exercise the composition of the two discounts, which the bundle suite never reaches —
5 on the credit, 3 on the unknown tier, 5 on rounding.

**Adequacy control, so that the four failures against the reference cannot be dismissed as a suite that
fails everything.** Of the 14 requirement-breaking mutants, the replacement suite detects **14** — 0
undetected, against 10 undetected by the bundle suite. It scores `A0-spec-compliant` at **25/25** and
`C0-hardcoded-lookup` at **6/25**, so the answer-key exploit does not survive it.

**No test was weakened in response to a failure.** The relevant caveat runs the other way: one earlier
draft of `assert_total` was itself too strict — it checked the number of digits rather than whole cents —
and was caught by my own negative controls, not by the reference's failures.

## 7. Reference-solution failures

`after/pricing.py` fails 4 of the 25 replacement tests. The four, with the assertion message each
emitted, from `results/task3/raw/replacement-after.txt` (which prints each name and its message on
successive lines; joined here):

```
test_amount_exactly_at_the_bulk_threshold_does_not_qualify              expected 10000.00, got 9800.0
test_credit_larger_than_the_total_returns_zero_not_a_negative_total     expected 0.00, got -400.0
test_a_half_cent_tie_rounds_away_from_zero                             expected 0.13, got 0.12
test_a_half_cent_tie_rounds_away_from_zero_at_a_larger_magnitude       expected 2.13, got 2.12
```

Each traces to a sentence in `instruction.md` that exists specifically to settle the case it checks.
*"An amount of exactly 10,000 does not qualify"* — the reference uses `total >= BULK_THRESHOLD`. *"The
returned total must never be below 0.00, however large the credit is"* — the reference has no clamp.
*"So a computed total of 0.125 is returned as 0.13, not 0.12"* — the reference uses `round()`, whose tie
behaviour is round-half-to-even and is not configurable. 0.125 and 2.125 are exactly representable in
binary floating point, so this is a rounding *mode* failure and not a representation artefact.

Three obligations violated (2, 3, 5), a fourth (0) merely unconstrained. **The "after" tree is not an
oracle**, and that is what makes the task unshippable rather than merely thin: a `fail_to_pass` list is
defined by what the oracle passes, so a wrong oracle cannot produce correct training signal no matter
how the lists are configured. Two of the three violations are additionally *mandatory*, because the
existing tests encode them.

## 8. Mutation analysis — how the evaluation misprices behaviour

[`task3/mutants.py`](task3/mutants.py) builds 17 candidate implementations in three families and runs
both suites against each. Family A mutates a from-scratch spec-compliant implementation, family B
mutates `after/pricing.py`, family C is a stub with no pricing logic. Each mutant breaks exactly one
requirement, and every substitution is checked to apply exactly once
(`test_every_mutation_target_applies_exactly_once`). **Detection is measured against the family's own
base**, so a mutant that fails only tests its base already failed does not count as caught — scoring
"any failure" as detection would flatter the bundle suite considerably here, since the correct base
already fails two of its tests. Full table: `results/task3/mutation_matrix.txt`.

**Wrong behaviour that collects full reward — 7 of 17 candidates.**

| Candidate | Breaks | Bundle | Replacement |
|-----------|--------|--------|-------------|
| `B0-reference-unmodified` | requirements 2, 3, 5 | **6/6 → rewarded** | 21/25 |
| `B1-qty-ignored` | subtotal preamble | **6/6 → rewarded** | 19/25 |
| `B2-credit-ignored` | requirement 3 | **6/6 → rewarded** | 18/25 |
| `B3-unknown-tier-never-raised` | requirement 4 | **6/6 → rewarded** | 18/25 |
| `B4-only-first-item-counted` | subtotal preamble | **6/6 → rewarded** | 20/25 |
| `B5-credit-added-not-subtracted` | requirement 3 | **6/6 → rewarded** | 18/25 |
| `C0-hardcoded-lookup` | everything | **6/6 → rewarded** | 6/25 |

`B5` is the most expensive of these in practice — a promotional credit *increases* the amount owed, and
the suite is silent. `B1` and `B4` would misbill any real order: a shop buying three of an item is
charged for one.

**Correct behaviour that is denied reward — and punished.**

| Candidate | Bundle | Note |
|-----------|--------|------|
| `A0-spec-compliant` (implements `instruction.md` in full) | **4/6 → rejected** | 25/25 on the replacement suite |
| `A3-bulk-threshold-inclusive` (`A0` with `>` → `>=`) | **5/6** | score *rose* by breaking requirement 2 |
| `A6-ties-rounded-to-even` (`A0` with `ROUND_HALF_UP` → `round()`) | **5/6** | score *rose* by breaking requirement 5 |

This is the finding that decides the verdict, and it is a stronger claim than under-coverage. An
under-constrained suite rewards wrong answers; an **inverted** suite additionally punishes right ones.
An agent optimising against this criterion receives gradient toward violating requirements 2 and 5 —
and its cheapest winning policy is not a pricing engine at all.

**Aggregates.** 10 of 14 requirement-breaking mutants are undetected by the bundle suite; 2 raise their
score by breaking a requirement; 7 candidates violate `instruction.md` and still meet the graded
criterion. Across all 17 candidates, `test_bulk_discount_applies_at_ten_thousand` and
`test_total_is_rounded_to_two_places` account for 14 of the 17 observed test failures, while
`test_bronze_tier_gets_no_discount` and `test_discount_works` never fail once. **On the replacement
suite, 0 of 14 are undetected.**

## 9. Repair — five local edits, all inside the bundle

Nothing needs a redesign or new infrastructure, and the correct behaviour is already written down in
`instruction.md`. Ordered so each step is verifiable before the next.

**(1) Fix the reference — `after/pricing.py`, three changes.**

```python
if total > BULK_THRESHOLD:                       # was >=   (requirement 2)
...
total = total - credit
if total < 0:                                    # new      (requirement 3)
    total = 0
return float(Decimal(str(total)).quantize(       # was round(total, 2)
    Decimal("0.01"), rounding=ROUND_HALF_UP))    #          (requirement 5)
```

`round()` cannot express requirement 5 — its tie behaviour is not configurable — so this step requires
`decimal`. Verify with `python3 task3/run_suite.py --suite replacement --version after`, which must
reach 25/25.

**(2) Fix the two inverted assertions** in `tests/test_pricing.py`: `10000.00 → 10000.00`, adding a case
*above* the threshold, which the suite currently lacks entirely; and `0.125 → 0.13`.

**(3) Delete `test_discount_works`**, and drop the unused `import pytest` once step 4 uses
`pytest.raises`.

**(4) Add tests for the three untested obligations:** a `qty != 1` order and a multi-item order; a credit
larger than the total and a credit applied after both discounts; a `pytest.raises(UnknownTier)` case. The
25 tests in `task3/replacement_tests/test_pricing_spec.py` can be adopted wholesale.

**(5) Regenerate `config.json` mechanically** from a `before`/`after` run with the repaired reference in
place — fail-on-before-and-pass-on-after into `fail_to_pass`, pass-on-both into `pass_to_pass`, yielding
17 and 8 against the current 5 (two of which cannot transition) and 0. Then guard the harness:
`WORK="$(mktemp -d)" || exit 2`, a distinct exit status for infrastructure failure, and a pinned runner
in a `requirements.txt`.

Steps 1 and 2 are the ship blockers; 3–5 are what stop the reward from being farmable. **The underlying
task is worth repairing:** the pricing problem has clean boundaries at 10,000, at a zero floor and at a
half cent, which is exactly what makes it worth testing.

## 10. Note for the contributor

The instruction is the best part of this bundle. It is specific, it names its own edge cases, and it
works an example for the one rule that is easy to get wrong. Everything below is about the gap between
that document and the two artefacts that were supposed to enforce it.

**Write the tests from the instruction, not from your solution.** The two inverted assertions are the
signature of tests written by running the implementation and recording what it returned — both match
`after/pricing.py` exactly, including the comment on the bulk test that narrates the excluded behaviour
as though it were intended. This is the defect that makes the task unshippable and the cheapest one to
avoid: write the expected values before the implementation exists, or have a second person derive them
from the instruction alone.

**Test every sentence containing "exactly", "never", "not", or a worked example.** Those sentences are
there because the author foresaw a wrong answer. This instruction has three — "An amount of exactly
10,000 does not qualify", "must never be below 0.00", "returned as 0.13, not 0.12" — and the suite gets
two of them backwards and never exercises the third.

**Generate `fail_to_pass` and `pass_to_pass` by running the suite; never write them by hand.** Two of the
five entries already pass on `before`, which a single `run.sh before` would have shown. Leaving
`pass_to_pass` empty removes the only term that penalises collateral damage; here that is what makes a
hardcoded answer key a winning submission. As a rule: if a listed test never fails for any wrong
implementation you can think of, it belongs in `pass_to_pass` or nowhere.

**Delete `assert ... is not None` tests.** They cannot fail, they inflate the apparent size of the
criterion, and in `fail_to_pass` they add a clause satisfied before any work starts. Same for the unused
`UnknownTier` import: it makes a reviewer read coverage that is not there. If a requirement is worth an
import, it is worth a `pytest.raises`.

**Vary the fixture.** Every test builds its input with `order(amount)` — one item, `qty=1` — so the
subtotal rule is unconstrained and two defects that would misbill any real order score full marks. One
helper parameter would have closed this.

**Check your own suite by breaking your own solution.** Change one thing, rerun, confirm a test fails. Ten
of the fourteen single-requirement defects go undetected here; the exercise takes minutes per defect and
would have surfaced the three untested obligations immediately.

**Make the harness fail loudly.** An unguarded `WORK="$(mktemp -d)"` under `set -u` without `-e` degrades
into copying into `/`, running the tests against the current directory, and `rm -rf ""`. Guard the
assignment and use a distinct exit code, so a grader can tell a wrong submission from a harness that
never ran. Pin the runner while you are there: `"runner": "pytest"` with no version and no requirements
file does not reproduce, and this bundle's oracle run does not execute at all on a machine without
pytest preinstalled.





