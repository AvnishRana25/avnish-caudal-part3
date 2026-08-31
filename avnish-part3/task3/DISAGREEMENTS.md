# Disagreement table — `task-review` pricing task

Every meaningful inconsistency between `task-review/instruction.md`, `task-review/tests/`, and
`task-review/after/pricing.py`. Each entry states what the instruction requires, what the test
actually checks, what the reference solution actually does, which component is wrong, and why.

| ID | Subject | Instruction | Test | Reference | Wrong component |
|----|---------|-------------|------|-----------|-----------------|
| D1 | bulk discount at exactly 10,000 | excluded | asserts it applies | applies it (`>=`) | **test + reference** |
| D2 | rounding of a half cent | 0.125 → 0.13 | asserts 0.12 | returns 0.12 | **test + reference** |
| D3 | credit larger than the total | clamp at 0.00 | silent | returns a negative total | **reference + test (omission)** |
| D4 | unknown tier raises | required | imports the symbol, asserts nothing | correct | **test** |
| D5 | subtotal over items and quantities | sum of `price * qty` | single item, `qty=1` only | correct | **test** |
| D6 | `test_discount_works` | no such requirement | `is not None` | satisfies it trivially | **test** |
| D7 | `test_bronze_tier_gets_no_discount` | requirement 1 | correct assertion | correct | **config.json** |
| D8 | `run.sh` scratch directory | n/a | n/a | n/a | **harness** |
| D9 | runner declared but not pinned | n/a | `import pytest` unused | n/a | **harness/test** |

Two of the five numbered requirements are contradicted by the tests that claim to check them. Both
contradictions match the reference solution's behaviour exactly, which is the signature of tests
written from the implementation rather than from the specification.

---

## D1 — the bulk discount at exactly 10,000

**What the instruction requires.** "If the amount remaining after the tier discount is **more than
10,000**, apply a further 2% discount to it. An amount of exactly 10,000 does not qualify." A
strict inequality, with a second sentence spent on the boundary case to remove any doubt.

**What the test actually checks.** `test_bulk_discount_applies_at_ten_thousand` asserts
`apply_discount(order(10000.00), "bronze") == 9800.00` — that an amount of exactly 10,000 *does*
qualify. Its comment ("10,000 at bronze stays 10,000, then the bulk discount takes it to 9,800")
narrates the excluded behaviour as if it were the requirement.

**What the reference solution does.** `after/pricing.py` uses `if total >= BULK_THRESHOLD:`, so
10,000 qualifies. Measured: `apply_discount(order(10000.00), "bronze")` returns `9800.0`.

**Which component is wrong.** The test and the reference solution. The instruction is not
ambiguous; it is the only one of the three that addresses the boundary explicitly.

**Why.** The instruction's second sentence exists precisely to settle `>` versus `>=`, so no
reading of it supports the reference's behaviour. The consequence is not merely a missing check: a
submission that implements the requirement correctly *fails* this test. Measured — the
spec-compliant implementation `A0` scores 4/6 on the existing suite and is denied reward, while
`A3-bulk-threshold-inclusive`, which is `A0` with `>` changed to `>=`, scores 5/6. Breaking
requirement 2 raises the score by one test.

---

## D2 — rounding of a half cent

**What the instruction requires.** "The returned total is rounded to 2 decimal places, with halves
rounded away from zero. So a computed total of 0.125 is returned as 0.13, not 0.12."

**What the test actually checks.** `test_total_is_rounded_to_two_places` asserts
`apply_discount(order(0.125), "bronze") == 0.12` — the exact value the instruction names as wrong,
in the same sentence.

**What the reference solution does.** Returns `round(total, 2)`. Python's built-in `round` uses
banker's rounding (ties to even), so `round(0.125, 2)` is `0.12`. Measured: the reference returns
`0.12`. Satisfying the requirement needs `decimal.Decimal` with `ROUND_HALF_UP`, or equivalent.

**Which component is wrong.** The test and the reference solution.

**Why.** 0.125 is exactly representable in binary floating point, so this is not a float
representation artifact — it is a rounding *mode* disagreement, and the instruction states the mode
in words ("away from zero") and then works the example. As with D1, a correct submission fails this
test: `A6-ties-rounded-to-even` scores 5/6 against the spec-compliant base's 4/6, so here too
breaking the requirement raises the score.

---

## D3 — a credit larger than the total

**What the instruction requires.** "Subtract `credit` after all discounts have been applied. The
returned total must never be below 0.00, however large the credit is."

**What the test actually checks.** Nothing. No test in the suite passes a `credit` argument, so the
clamp is unconstrained — and so is the ordering clause in the same sentence.

**What the reference solution does.** `total = total - credit` with no floor. Measured:
`apply_discount(order(100.00), "bronze", credit=500.00)` returns `-400.0`, a negative amount owed.

**Which component is wrong.** The reference solution violates the requirement; the test suite fails
to notice because it never exercises the parameter.

**Why.** This is the one requirement where instruction and reference disagree *without* a test
taking sides, so it is invisible to anyone who only runs the suite — the reference passes 6/6 while
returning a negative total. Because the clamp is unconstrained, two credit defects grafted onto the
reference score 6/6 and collect full reward: `B2-credit-ignored` (the argument is accepted and
discarded) and `B5-credit-added-not-subtracted` (a promotional credit *increases* the amount owed).
Deleting the clamp from a spec-compliant implementation (`A4-zero-clamp-removed`) fails no test its
base passed, so it too is undetected. The replacement suite's
`test_credit_larger_than_the_total_returns_zero_not_a_negative_total` fails against the reference —
measured, `expected 0.00, got -400.0` — and per the audit brief it was not weakened.

---

## D4 — an unrecognised tier must raise `UnknownTier`

**What the instruction requires.** "A `customer_tier` that is not one of the three recognised
values raises `UnknownTier`."

**What the test actually checks.** Nothing, while appearing to. Line 3 of the test file is
`from pricing import apply_discount, UnknownTier`; `UnknownTier` is never referenced again, and
there is no `pytest.raises` anywhere in the suite.

**What the reference solution does.** Correct: `if customer_tier not in TIER_DISCOUNT: raise
UnknownTier(customer_tier)`, checked before any arithmetic.

**Which component is wrong.** The test suite alone. This is the only requirement the reference
implements exactly as written and gets no credit for.

**Why.** The unused import is worse than no import, because it simulates coverage: a reviewer
skimming the file sees the exception named at the top and reads a check that is not there. It does
enforce one thing by accident — the symbol must exist or collection fails, so deleting the class is
caught — but never raising it is not. Measured: `A5-unknown-tier-treated-as-bronze` and
`B3-unknown-tier-never-raised` both price an unknown tier at 0% instead of raising, and both are
undetected; `B3` scores 6/6 and collects full reward.

---

## D5 — the subtotal is the sum of `price * qty` across all items

**What the instruction requires.** From the preamble: "`items` is a list of dictionaries, each with
a `price` and a `qty`. The subtotal is the sum of `price * qty` across all items."

**What the test actually checks.** Effectively nothing. Every test builds its input with the local
helper `order(amount)`, which returns `[{"price": amount, "qty": 1}]` — one item, quantity one. At
that input both the multiplication and the summation are no-ops, so neither is constrained.

**What the reference solution does.** Correct: `sum(item["price"] * item["qty"] for item in items)`.

**Which component is wrong.** The test suite. The single-item, `qty=1` helper is used by all six
tests, so no input in the bundle can distinguish a correct subtotal from a broken one.

**Why.** The subtotal is upstream of all five numbered requirements, so an error there corrupts
every later step while every existing assertion still passes. Measured: `B1-qty-ignored` (the `qty`
factor is dropped) scores 6/6, and `B4-only-first-item-counted` (everything after the first line
item is lost) also scores 6/6. Both are rewarded in full — a shop selling three of an item would be
billed for one.

---

## D6 — `test_discount_works` asserts nothing falsifiable

**What the instruction requires.** Nothing. No requirement in `instruction.md` corresponds to this
test, and its name names no behaviour.

**What the test actually checks.** That the return value is not `None`:

```python
def test_discount_works():
    assert apply_discount(order(50.00), "bronze") is not None
```

**What the reference solution does.** Satisfies it trivially, as does every implementation that
returns a number — including `before/pricing.py`, which implements none of the five requirements.

**Which component is wrong.** The test. It is also listed in `fail_to_pass`, which is the part that
does damage.

**Why.** The test cannot fail unless the function raises or returns `None`. Measured: it passes on
the unsolved repository, on the reference, and on all seventeen candidates in the mutation matrix —
zero discriminating signal. Listing it in `fail_to_pass` asserts it fails on `before`, and it does
not, so the graded criterion contains a clause that is satisfied before any work is done. Combined
with D7, two of the six tests never fail for any candidate examined: this one because it cannot,
and `test_bronze_tier_gets_no_discount` because no candidate alters the bronze rate. The difference
matters — the bronze test is falsifiable and merely unexercised; this one is not falsifiable at all.

---

## D7 — the one test that belongs in `pass_to_pass` is in neither list

**What the instruction requires.** Requirement 1, in part: "`bronze` gets 0%".

**What the test actually checks.** Correctly, `apply_discount(order(100.00), "bronze") == 100.00`.
This is a sound assertion against a real requirement.

**What the reference solution does.** Correct — 100.00. It also passes on `before`, because
returning the plain subtotal happens to be right for bronze.

**Which component is wrong.** `tests/config.json`. `test_bronze_tier_gets_no_discount` appears in
neither `fail_to_pass` nor `pass_to_pass`, so the only test in the suite that both passes in both
versions and asserts a genuine requirement is excluded from grading altogether.

**Why.** A test that passes before and after is by definition a regression test, and this one is the
suite's only candidate. Leaving `pass_to_pass` empty while omitting it means a submission may break
bronze pricing outright without penalty, provided the five `fail_to_pass` entries pass. The omission
also indicates the lists were not derived by running the suite against both versions — the same
process failure that put two already-passing tests in `fail_to_pass` (D6 and
`test_total_is_rounded_to_two_places`). See `task3/FAIL-TO-PASS.md` for the per-test table.

---

## D8 — `run.sh` does not check that its scratch directory exists

**What the instruction requires.** Nothing; `run.sh` is harness, not specification. It is in scope
because the audit brief requires running it, and because it decides what a grader observes.

**What the harness actually does.** Lines 5–15 of `task-review/run.sh`:

```bash
set -u
WORK="$(mktemp -d)"
cp "$HERE/$VERSION/pricing.py" "$WORK/"
cp -R "$HERE/tests" "$WORK/"
cd "$WORK" && PYTHONPATH="$WORK" python3 -m pytest tests/ -v
RC=$?
rm -rf "$WORK"
echo "--- $VERSION: exit code $RC ---"
exit $RC
```

`set -u` without `-e` means a failing command does not stop the script, and `-u` does not fire here
because `WORK` *is* assigned — to the empty string. Every subsequent use of `"$WORK"` then degrades
silently. Measured, both versions in this environment:

```
mktemp: mkdtemp failed on /var/folders/.../T/tmp.y65wPGjNOC: Operation not permitted
cp: /pricing.py: Operation not permitted
cp: /tests: Operation not permitted
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3: No module named pytest
--- after: exit code 1 ---
```

**What the reference solution does.** Not applicable.

**Which component is wrong.** The harness.

**Why.** Three failure modes, in increasing order of severity. (1) `cp "…/pricing.py" "/"` — the
`cp:` lines name `/pricing.py`, so with an empty `WORK` the script attempts to write the
implementation into the filesystem root; on a machine where the user can write there, it would.
(2) `cd ""` succeeds and does not move, and `PYTHONPATH=""` falls back to the current directory, so
on such a machine the run would silently grade the *source tree* — whichever `pricing.py` happens to
be adjacent — rather than the staged copy, with `before` and `after` no longer isolated from each
other. (3) `rm -rf ""` returns 0 without doing anything, so the failure leaves no trace. Both
confirmed by direct probe: `cd ""` exits 0 and stays put; `rm -rf ""` exits 0 silently.

Independently: the script exits 1 whether pytest reported failures, pytest was absent, or the
scratch directory was never created. A grader consuming the exit status cannot distinguish "the
submission is wrong" from "the harness never ran", and the `after` run — the oracle run, which must
be green for the task to be gradeable — returns the same 1 as a failing submission. Two lines fix
it: `WORK="$(mktemp -d)" || exit 1` and a distinct exit status for infrastructure failure.

---

## D9 — the runner is named but not pinned, and the import it needs is unused

**What the instruction requires.** Nothing directly; `instruction.md` does not mention pytest.

**What the test actually checks.** `config.json` line 2 declares `"runner": "pytest"`, and line 1 of
`test_pricing.py` is `import pytest` — which the file never uses, since there is no `pytest.raises`
anywhere (D4). So the only pytest dependency the suite genuinely has is the runner itself; the
import is dead weight that nonetheless makes the module fail to load without pytest installed.

**What the reference solution does.** Not applicable.

**Which component is wrong.** The harness, with the test file contributing. The bundle names a
third-party runner, ships no `requirements.txt`, `pyproject.toml` or version constraint, and
`run.sh` invokes `python3 -m pytest` against whatever interpreter is first on `PATH`.

**Why.** Nothing in the bundle establishes that its own oracle run can be reproduced. Measured: in
this environment `python3 -m pytest` reports `No module named pytest`, so the bundle as shipped
cannot execute a single test — the audit's own results come from a pytest-free executor
(`task3/run_suite.py`) written for that reason. An unpinned runner is also a silent-behaviour-change
risk for a graded artefact: assertion rewriting, collection order and `-v` output formatting are all
version-dependent, and a `fail_to_pass` list keyed on node IDs is only meaningful against a fixed
collector. The dead `import pytest` is the cheapest part to fix and the most misleading to leave:
together with the unused `UnknownTier` import beside it, the file's first three lines advertise
capabilities the suite does not exercise.

---

## Which component to trust

`instruction.md` is the only one of the three that is internally consistent. It states each rule,
and where a rule has an edge it names the edge and works the example: "An amount of exactly 10,000
does not qualify", "0.125 is returned as 0.13, not 0.12", "must never be below 0.00, however large
the credit is". Every disagreement above resolves in its favour, and no reading of it supports the
reference's behaviour on D1, D2 or D3. Two consequences follow.

**The reference solution is not an oracle.** It violates three of the six obligations (D1, D2, D3)
and is unconstrained on a fourth (D5). It passes 6/6 because two of the six tests were written to
match it rather than the specification, which is why "the existing tests pass" carries no
information about correctness here. Measured, the reference fails 4 of the 25 replacement tests.

**The tests do not merely under-constrain; they invert.** The distinction matters for the verdict.
An under-constrained suite rewards wrong answers (D3, D4, D5: `B1`, `B2`, `B3`, `B4`, `B5` all score
6/6 while breaking a documented rule). An inverted suite additionally *punishes* right ones: the
fully spec-compliant `A0` scores 4/6 and is denied reward, and the two single-line edits that break
requirements 2 and 5 each raise its score to 5/6. A submission optimising against this suite is
being taught, with gradient, to violate the specification it was given — and the cheapest winning
policy is not a pricing engine at all: `C0-hardcoded-lookup`, a table of the six graded calls with
no arithmetic, scores 6/6 and 6/25.

**Repair scope.** D1, D2 and D3 require changing `after/pricing.py` and two assertions in
`tests/test_pricing.py`; D4, D5 and the missing halves of D2 require new tests; D6 and D7 require
editing `config.json`; D8 and D9 require two lines in `run.sh` and a pinned dependency. All nine are
inside the bundle. The ship verdict and the ordered repair list are in `task3/RESULTS.md`.
