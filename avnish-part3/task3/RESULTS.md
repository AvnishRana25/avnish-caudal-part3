# Task 3 — measured results, verdict and repair plan

Working evidence for the `task-review` audit. This is the record the review is built from, not the
review itself: every number below is reproducible from the artefacts in `results/task3/`, and the
companion documents carry the detail — `task3/REQUIREMENT-MATRIX.md` (requirement-to-test mapping),
`task3/DISAGREEMENTS.md` (D1–D9), `task3/FAIL-TO-PASS.md` (the graded criterion).

## How to reproduce

```bash
./task3/reproduce.sh
```

Five steps: the bundle's own `run.sh` for both versions; the negative controls on the audit tooling;
both suites against both versions; the mutation matrix; then a `shasum -a 256 -c` of the ten
deterministic artefacts against `results/task3/artefacts.sha256`.

Individual steps, all from the repository root with `PYTHONPATH=.`:

```bash
python3 task3/run_suite.py --suite bundle --version both
python3 task3/run_suite.py --suite replacement --version both
python3 task3/mutants.py
python3 tools/pytest_fallback.py task3/tests -v
```

`task-review/` is read-only in this assessment and was not modified. The replacement suite is
`task3/replacement_tests/test_pricing_spec.py`; it is staged against each version's `pricing.py` in
a scratch directory under `$TMPDIR`, so neither version is edited in place.

## 1. The bundle's own runner does not run

`./task-review/run.sh before` and `./task-review/run.sh after` both fail before reaching a single
assertion. Captured verbatim in `results/task3/raw/run_sh-after.txt`:

```
mktemp: mkdtemp failed on /var/folders/.../T/tmp.y65wPGjNOC: Operation not permitted
cp: /pricing.py: Operation not permitted
cp: /tests: Operation not permitted
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3: No module named pytest
--- after: exit code 1 ---
```

Two independent defects, both findings rather than environment noise (D8, D9). `run.sh` uses
`set -u` without `-e` and never checks `mktemp`, so `WORK` becomes the empty string and the script
carries on: it attempts `cp … /pricing.py` into the filesystem root, `cd ""` succeeds without
moving, and `rm -rf ""` cleans up nothing. On a host where the root is writable, the run would
silently grade whichever `pricing.py` sits in the current directory instead of the staged copy.
Separately, `config.json` declares `"runner": "pytest"` with no pinned version and the bundle ships
no requirements file, so the oracle run is not reproducible from the bundle alone.

Both failures surface as exit code 1 — the same status a failing submission produces. A grader
reading the exit status cannot tell "the submission is wrong" from "the harness never ran".

Because `task-review/` cannot be edited, the measurements below come from a pytest-free executor
(`task3/_exec_suite.py`, driven by `task3/run_suite.py`) that stages each version under `$TMPDIR`,
collects tests in definition order, and provides the `pytest.raises` shim the suites need. Its
behaviour is pinned by 13 negative controls in `task3/tests/test_tooling.py`, all passing.

## 2. The bundle suite against both versions

`results/task3/raw/bundle-{before,after}.json`:

| Test | `before` | `after` |
|------|----------|---------|
| `test_bronze_tier_gets_no_discount` | pass | pass |
| `test_silver_tier_gets_five_percent_off` | fail | pass |
| `test_gold_tier_gets_ten_percent_off` | fail | pass |
| `test_bulk_discount_applies_at_ten_thousand` | fail | pass |
| `test_total_is_rounded_to_two_places` | pass | pass |
| `test_discount_works` | pass | pass |
| | **3 passed, 3 failed** | **6 passed, 0 failed** |

The oracle run is green, which is the entire basis on which this task would ship. It is not
sufficient: two of the six tests assert values `instruction.md` names as wrong, and three of the six
obligations are not tested at all (`task3/REQUIREMENT-MATRIX.md`). Of the five `fail_to_pass`
entries, three transition, two already pass on `before`, and one of the three transitions requires a
spec violation — leaving two load-bearing correct clauses, both testing requirement 1
(`task3/FAIL-TO-PASS.md`).

## 3. The replacement suite against both versions

25 tests derived from `instruction.md` alone, one or more per numbered requirement plus the subtotal
preamble, each with the arithmetic behind its expected value written out in a comment.
`results/task3/raw/replacement-{before,after}.json`:

| Version | Result |
|---------|--------|
| `before` | 8 passed, 17 failed |
| `after` (the reference solution) | **21 passed, 4 failed** |

The reference solution fails four faithful replacement tests, with the assertion message each emitted
(`results/task3/raw/replacement-after.txt` prints each name and its message on successive lines; joined
here):

```
test_amount_exactly_at_the_bulk_threshold_does_not_qualify        expected 10000.00, got 9800.0
test_credit_larger_than_the_total_returns_zero_not_a_negative_total   expected 0.00, got -400.0
test_a_half_cent_tie_rounds_away_from_zero                       expected 0.13, got 0.12
test_a_half_cent_tie_rounds_away_from_zero_at_a_larger_magnitude expected 2.13, got 2.12
```

**No test was weakened in response.** Each of the four traces to a sentence in `instruction.md` that
exists specifically to settle the case it checks:

- *"An amount of exactly 10,000 does not qualify."* The reference uses `total >= BULK_THRESHOLD`.
- *"The returned total must never be below 0.00, however large the credit is."* The reference has no
  clamp; a 500.00 credit against a 100.00 order returns −400.00.
- *"So a computed total of 0.125 is returned as 0.13, not 0.12."* The reference uses `round()`, which
  takes ties to even. 0.125 and 2.125 are exactly representable in binary floating point, so this is
  a rounding *mode* failure, not a representation artifact.

What it means for shipping: the "after" tree is not an oracle. A grader that treats it as ground
truth propagates three specification violations into every submission it scores, and the two the
existing tests encode become mandatory. Details in `task3/DISAGREEMENTS.md` D1–D3.

## 4. Mutation analysis — how the evaluation misprices behaviour

`task3/mutants.py` builds 17 candidate implementations in three families and runs both suites against
each. Family A mutates a from-scratch spec-compliant implementation; family B mutates
`after/pricing.py`; family C is a stub with no pricing logic. Each mutant breaks exactly one
requirement, and every substitution is checked to apply exactly once (control:
`test_every_mutation_target_applies_exactly_once`). Detection is measured **against the family's own
base**, so a mutant that fails only tests its base already failed does not count as caught — scoring
"any failure" as detection would flatter the suite considerably here, since the correct base already
fails two tests. Full table: `results/task3/mutation_matrix.txt`.

**Wrong behaviour that collects full reward — 7 candidates.**

| Candidate | Breaks | Bundle | Replacement |
|-----------|--------|--------|-------------|
| `B0-reference-unmodified` | requirements 2, 3, 5 | **6/6 → rewarded** | 21/25 |
| `B1-qty-ignored` | subtotal preamble | **6/6 → rewarded** | 19/25 |
| `B2-credit-ignored` | requirement 3 | **6/6 → rewarded** | 18/25 |
| `B3-unknown-tier-never-raised` | requirement 4 | **6/6 → rewarded** | 18/25 |
| `B4-only-first-item-counted` | subtotal preamble | **6/6 → rewarded** | 20/25 |
| `B5-credit-added-not-subtracted` | requirement 3 | **6/6 → rewarded** | 18/25 |
| `C0-hardcoded-lookup` | everything | **6/6 → rewarded** | 6/25 |

`C0` is the reward floor: 21 lines, a dictionary keyed on `(subtotal, tier, credit)` holding the six
graded calls, `0.0` for anything else. No tier table, no threshold, no rounding, no credit
arithmetic. It satisfies the graded criterion in full. `B5` is the most expensive in practice — a
promotional credit *increases* the amount owed, and the suite is silent.

**Correct behaviour that is denied reward — and punished.**

| Candidate | Bundle | Note |
|-----------|--------|------|
| `A0-spec-compliant` (implements `instruction.md` in full) | **4/6 → rejected** | 25/25 on the replacement suite |
| `A3-bulk-threshold-inclusive` (`A0` with `>` → `>=`) | **5/6** | score *rose* by breaking requirement 2 |
| `A6-ties-rounded-to-even` (`A0` with `ROUND_HALF_UP` → `round()`) | **5/6** | score *rose* by breaking requirement 5 |

This is the finding that decides the verdict. The evaluation does not merely fail to detect wrong
answers; it assigns strictly higher reward to two specific specification violations. An agent
optimising against this criterion receives gradient toward breaking requirements 2 and 5.

**Aggregates.** 10 of 14 requirement-breaking mutants are undetected by the bundle suite; 2 raise
their score by breaking a requirement; 7 candidates violate `instruction.md` and still meet the
graded criterion. Across all 17 candidates, `test_bulk_discount_applies_at_ten_thousand` and
`test_total_is_rounded_to_two_places` account for 14 of the 17 test failures observed, and
`test_bronze_tier_gets_no_discount` and `test_discount_works` never fail once.

**Control on my own suite.** 0 of 14 requirement-breaking mutants are undetected by the replacement
suite — mutation adequacy holds, so its 4 failures against the reference are not an artifact of a
suite that fails everything. It passes `A0-spec-compliant` 25/25, and scores `C0` at 6/25, so the
answer-key exploit does not survive it.

## 5. Verdict: **do not ship**

Not "the tests are thin". Three specific defects, each measured, each sufficient on its own:

1. **The reference solution violates the specification it is paired with.** It fails 4 of 25
   replacement tests derived from `instruction.md`, on requirements 2, 3 and 5. A task whose oracle
   is wrong cannot produce correct training signal no matter how the tests are configured, because
   the `fail_to_pass` list is defined by what the oracle passes.
2. **Two of the six tests assert behaviour the instruction forbids, and both are graded.** A fully
   spec-compliant submission scores 4/6 and is rejected; the two single-line edits that break
   requirements 2 and 5 each raise it to 5/6. The evaluation pays for specification violations.
3. **The criterion is satisfiable without the feature.** A 21-line lookup table of the six graded
   calls scores 6/6. With `pass_to_pass` empty there is no term that penalises it, and five further
   defect variants — including one where a promotional credit increases the amount owed — also score
   6/6.

Supporting, not decisive on its own: the harness cannot run as shipped and reports infrastructure
failure and test failure with the same exit code (D8), and the runner is unpinned with no
requirements file (D9).

The narrowest accurate statement of the problem: **of the six obligations in `instruction.md`, one is
genuinely tested, two are tested backwards, and three are untested.** Three of the five graded
clauses carry no correct signal, and two of them actively reward incorrect behaviour.

## 6. Can it be repaired inside the bundle? Yes — five edits, all local

Nothing here needs a redesign or new infrastructure. Every defect is a small change to a file already
in `task-review/`, and the correct behaviour is already written down in `instruction.md`. Ordered so
that each step is verifiable before the next:

**(1) Fix the reference solution — `after/pricing.py`, three changes.**

```python
if total > BULK_THRESHOLD:                       # was >=   (requirement 2)
...
total = total - credit
if total < 0:                                    # new      (requirement 3)
    total = 0
return float(Decimal(str(total)).quantize(       # was round(total, 2)
    Decimal("0.01"), rounding=ROUND_HALF_UP))    #          (requirement 5)
```

`round()` cannot express requirement 5 — its tie behaviour is round-half-to-even and is not
configurable — so this step requires `decimal`. Computing in `Decimal` from the subtotal onward is
cleaner than quantizing a float at the end; either satisfies the instruction. Verify with
`python3 task3/run_suite.py --suite replacement --version after`, which must reach 25/25.

**(2) Fix the two inverted assertions — `tests/test_pricing.py`.** `10000.00 → 10000.00` (and add a
case above the threshold, which the suite currently lacks entirely), and `0.125 → 0.13`.

**(3) Delete `test_discount_works`** and remove the unused `import pytest` once `pytest.raises` is
actually used by step 4.

**(4) Add tests for the three untested obligations:** a `qty != 1` order and a multi-item order
(preamble); a credit larger than the total, and a credit that must be applied after both discounts
(requirement 3); a `pytest.raises(UnknownTier)` case (requirement 4). The 25 tests in
`task3/replacement_tests/test_pricing_spec.py` can be adopted wholesale — they are derived from the
instruction, carry their arithmetic in comments, and detect all 14 requirement-breaking mutants.

**(5) Regenerate `config.json` mechanically** by running the repaired suite against both versions,
with the reference from step 1 in place: every test that fails on `before` and passes on `after` goes
in `fail_to_pass`, every test that passes on both goes in `pass_to_pass`. With the replacement suite
that yields 17 and 8 respectively, against the current 5 (of which 2 cannot transition) and 0. Then
fix `run.sh` — `WORK="$(mktemp -d)" || exit 2`, plus a distinct exit status for harness failure — and
pin the runner in a `requirements.txt`.

Steps 1 and 2 are the ship blockers; 3–5 are what stop the reward from being farmable. Estimated
effort is well under a day, and the resulting task is a good one: the underlying pricing problem has
clean boundaries at 10,000, at a zero floor, and at a half cent, which is exactly what makes it
worth testing.

## 7. Feedback for the contributor

The instruction is the best part of this bundle. It is specific, it names its own edge cases, and it
works an example for the one rule that is easy to get wrong. Everything below is about the gap
between that document and the two artefacts that were supposed to enforce it.

**Write the tests from the instruction, not from your solution.** The two inverted assertions are the
signature of tests written by running the implementation and recording what it returned. Both match
`after/pricing.py` exactly, including the comment on the bulk test that narrates the excluded
behaviour as though it were intended. This is the failure that makes the task unshippable, and it is
also the cheapest to avoid: write the expected values before the implementation exists, or have a
second person derive them from the instruction alone.

**Test every sentence that contains the words "exactly", "never", "not", or a worked example.** Those
sentences are there because the author foresaw a wrong answer. This instruction has three — "An
amount of exactly 10,000 does not qualify", "must never be below 0.00", "returned as 0.13, not 0.12"
— and the suite gets two of them backwards and does not exercise the third.

**Generate `fail_to_pass` and `pass_to_pass` by running the suite; never write them by hand.** Two of
the five entries already pass on `before`, which a single `run.sh before` would have shown. Leaving
`pass_to_pass` empty removes the only term that penalises collateral damage; here that is what makes
a hardcoded answer key a winning submission. As a rule: if a listed test never fails for any wrong
implementation you can think of, it belongs in `pass_to_pass` or nowhere.

**Delete `assert ... is not None` tests.** They cannot fail, they inflate the apparent size of the
criterion, and when listed in `fail_to_pass` they add a clause that is satisfied before any work
starts. Same for the unused `UnknownTier` import: it makes a reviewer read coverage that is not
there. If a requirement is worth an import, it is worth a `pytest.raises`.

**Vary the fixture.** Every test builds its input with `order(amount)` — one item, `qty=1` — so the
subtotal rule in the preamble is unconstrained, and two defects that would misbill any real order
(dropping `qty`, dropping every line after the first) score full marks. One helper parameter would
have closed this.

**Check your own suite by breaking your own solution.** Change one thing, rerun, and confirm a test
fails. Ten of the fourteen single-requirement defects I generated go undetected here; the exercise
takes minutes per defect and would have surfaced the three untested obligations immediately.

**Make the harness fail loudly.** `WORK="$(mktemp -d)"` unguarded under `set -u` without `-e` means a
failed `mktemp` degrades into copying into `/`, running the tests against the current directory, and
`rm -rf ""`. Guard the assignment, and use a distinct exit code so a grader can tell a wrong
submission from a harness that never ran. Pin the runner while you are there — `"runner": "pytest"`
with no version and no requirements file does not reproduce, and this bundle's oracle run does not
execute at all on a machine without pytest preinstalled.

## 8. Artefacts

| Path | Contents |
|------|----------|
| `task3/replacement_tests/test_pricing_spec.py` | 25 replacement tests, derived from `instruction.md` |
| `task3/REQUIREMENT-MATRIX.md` | requirement-to-test mapping, per obligation |
| `task3/DISAGREEMENTS.md` | disagreements D1–D9, five parts each |
| `task3/FAIL-TO-PASS.md` | the graded criterion, clause by clause |
| `task3/run_suite.py`, `task3/_exec_suite.py` | pytest-free staged runner |
| `task3/mutants.py` | 17-candidate mutation matrix |
| `task3/tests/test_tooling.py` | 13 negative controls on the above |
| `results/task3/raw/bundle-{before,after}.{json,txt}` | bundle suite, per test |
| `results/task3/raw/replacement-{before,after}.{json,txt}` | replacement suite, per test |
| `results/task3/raw/run_sh-{before,after}.txt` | the bundle's own runner, as shipped |
| `results/task3/mutation_matrix.{json,txt}` | per-candidate scores, both suites |
| `results/task3/artefacts.sha256` | hashes of the ten deterministic artefacts |

Artefacts carry no timestamps and absolute paths are scrubbed to `<STAGE>`/`<ROOT>`, so reruns are
byte-identical; `./task3/reproduce.sh` verifies this with `shasum -a 256 -c`. The `run_sh-*.txt` logs
are excluded from the manifest because they embed a random `mktemp` path. `task-review/` was not
modified.

