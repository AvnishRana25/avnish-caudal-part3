# AI usage

## 1. What was used, and for what

**Claude (Opus), driven through the Claude Code CLI as an agentic loop, wrote essentially all of the
code and all of the prose in this repository.** That includes the REINFORCE implementation and its
experiment runners, the Task 2 probe harness and generators, the Task 3 pytest-free executor and
mutation matrix, the repository-level integrity suite, the eight-step `validate.sh`, every report, and
this file. It ran the commands, read the outputs, and drafted the conclusions.

What I contributed is the part that is not delegable: scope and sequencing (which experiment next, and
when to stop), the discipline constraints below, adjudication when the model and the evidence
disagreed, and the decision about what counts as a finding versus an artefact of my own tooling. Where
the model produced a claim I could not tie to a saved number, the claim came out.

Nothing in `toy_env.py`, `mock_model.py`, `corpus/`, `tasks/`, `task-review/`, the `Makefile` or
`.gitignore` was modified. `requirements.txt` was extended, which the assessment explicitly invites.

## 2. Three rules that made the AI's output auditable

These exist because a fluent model will produce a confident, plausible, unfalsifiable write-up if you
let it — which is, not coincidentally, the exact failure Task 2 measures in `MockModel`.

**Pre-register, then measure.** Task 1's predictions were frozen in `task1/PREDICTIONS.md` before the
arms ran, and scored in `task1/OUTCOMES.md` afterwards (24 of 26 checkable predictions correct, one
partly right, one wrong — the miss is discussed in §3 and the partial in §3.1). Task 2's hypotheses were frozen in `task2/HYPOTHESES.md` before any
probe executed. A hypothesis registered in advance as *likely false* (H4, H5) is one the model cannot
retro-fit to whatever it found.

**Freeze the black-box artefacts before reading the source.** Seven Task 2 artefacts — the report, the
raw log, the probe code, the scorers, the generators, the harness and the verifier — were SHA-256'd
before `mock_model.py` was opened. `shasum -a 256 -c results/task2/blackbox_frozen.sha256` returns 7
OK, so the pre-source work is provably pre-source. The cost of that rule is visible: the frozen
`FINDINGS.md` still contains one claim my own data cannot support (§3), and it stays there, corrected
in `task2/RECONCILIATION.md` §6 rather than edited into the frozen file.

**Verify mechanically, not by re-reading.** `python3 -m task2.verify` re-derives all 18 Task 2 claim
rows from the raw log and re-runs the whole grid; `tools/trace_numbers.py` proves that every decimal
literal in a report appears in a saved artefact or is a named derivation; `tools/sizing.py` recomputes
the forward-looking arithmetic of the data order and asserts every identity in it; each task's tests
include negative controls that tamper with good data and require the checker to fail; and
`tests/test_submission.py` holds the twelve checks that only exist once the three tasks are one
deliverable — both hash manifests, every report's numbers against an explicit list of stated
derivations, every `x/y` rate against a saved count, and the read-only kit files still saying what the
reports audit them for. Reading a draft twice does not catch a transposed digit. These do.

## 3. Mistakes the AI made that reached a draft

Every one below was caught, and each is named with what caught it, because "the AI made mistakes" is
not a useful disclosure without that. They fall into three kinds.

### 3.1 Overclaiming from evidence that did not support it

| What it wrote | What the evidence said | What caught it |
|---|---|---|
| `A4-zero-clamp-removed` scores 6/6 and "collects full reward" | 4/6 — undetected, but not rewarded; the 6/6 belongs to `B2-credit-ignored` and `B5-credit-added-not-subtracted` | re-reading `results/task3/mutation_matrix.json` against the prose |
| "Each gate is the Wilson upper bound of the measured pre-fix baseline" (`DATA-ORDER` §10) | false for 2 of 6 rows: 0/280 is gated at 0.05 against a bound of 0.013534, 0/120 at 0.05 against 0.031019 | recomputing all six bounds independently |
| "a measured hold rate of 0.90 at n = 93 gives [0.826, 0.948]" | that interval belongs to 84/93 = 0.9032; a rate is only observable at an integer count | `tools/sizing.py`, written to recompute the planning arithmetic |
| the JSON weakness is "the first run of digits in the prompt" | it is the *sum* of every integer; 249 of 360 prompts had no integer and the rest exactly one, so the sample cannot separate the two rules | reading `mock_model.py` after the freeze |
| "All ten are inside the bundle", of nine disagreements | nine | counting |
| "Runs are deterministic given the seed", followed by three files being byte-stable (`task1-report` §10) | both true, and both silent about the fact that a rerun rewrites 28 of the 71 files in `results/task1/` — the ones carrying `wall_s` and `wall_seconds` — so the report's own timings do not survive it | the clean-environment retrain in `validate.sh`, which rewrote all 71 and left 43 identical |
| "`lr = 0.01` and `lr = 0.1` … every one of them inside the base-rate band" (`task1-report` §8.1) | false for `lr = 0.1`: above the band on all three seeds, 108 held-out passes in 9,600 samples against those seeds' 61 at step 0 | pooling the per-seed rates into counts instead of eyeballing four decimals against a two-decimal band |
| the 0.1472 `dense` shortfall, stated as a number with no uncertainty | directional only: paired by seed the gap is negative on four of five and its spread across seeds is as wide as its mean, so five seeds fix the sign and not the size | paired-by-seed differencing, which is what the matched-arm design was for and what the prose had not used |

Three of these are instructive. The digit claim was published in a frozen file and could not be
edited, so the honest repair was a correction in `task2/RECONCILIATION.md` §6 that says the original is
under-determined by its own data — which is a better outcome than a silently fixed file. The
counting error shows the model will produce a specific, confident cardinality without counting. And
the determinism claim is the one that only a clean-environment rerun could have caught: nothing about
the sentence was false, and it still left a reader expecting a byte-identical tree.

### 3.2 Measurement design errors — the ones that would have produced a wrong finding

- **A control arm that could not fail.** H3b's `negative` cell asked the model not to emit words its
  14-word output vocabulary cannot emit, so its 0/120 was arithmetic, not evidence. Caught by asking
  what the control arm *would* look like if the hypothesis were false. Now stated as a limitation in
  `task2/RECONCILIATION.md` and generalised in `memo.md` §5.
- **Mutation detection scored as "any failure".** That flatters a suite whose correct base already
  fails two of its own tests: a mutant that fails only those two would have counted as caught.
  Re-measured against each family's own base, which is what makes 10 of the 14 requirement-breaking
  mutants count as undetected.
- **An over-strict assertion helper.** A draft `assert_total` checked how many digits a total printed
  rather than whether it was a whole number of cents, so `Decimal("0.1300")` would have failed. Caught
  by the negative controls in `task3/tests/test_tooling.py` — my own tooling checks, not the audit.
- **Scoring only the dependent variable.** Task 2's W3 was already in the committed log (39 trials with
  four requirements, every one with a body width of three) and went unseen because the scorer asked
  only about the variable being manipulated.

### 3.3 Rounding, formatting and dependency defects

- **`%.4f` is not half-up rounding.** Python's `%`-formatting of a binary float disagrees with half-up
  rounding of the underlying exact decimal at `.xxx5` ties. Every quoted value in `task1-report.md` was
  re-derived with `decimal.Decimal` and `ROUND_HALF_UP`, and differences are computed from raw values
  and then rounded, never from rounded values. The same defect recurred later at `%.1f` — the wall-clock
  figures `65.3` and `113.5` were renderings of stored `65.35` and `113.55`, which round half-up to
  `65.4` and `113.6` — and again in a gate table where a Wilson bound of 0.023446 had been written as
  0.024. Recurrence is the point: the model fixed the instance, not the class, until the check was
  mechanised in `tools/trace_numbers.py`. (Those four timings are quoted from the run that was on disk
  at the time; the clean-environment retrain has since replaced every stored timing, which is itself a
  limitation stated in `README.md`.)
- **`tools/trace_numbers.py` v1 was too weak to be worth running.** Reading only raw CSV cells produced
  52 false flags — across-seed means, curve means, timings — which is a check nobody would keep using.
  Fixed by adding per-step and global column aggregates in `Decimal`, recursive JSON scalars, and
  numeric literals from saved text logs. It now reports 6 flags on `task1-report.md`, each a stated
  derivation, and 0 on `review.md`.
- **The `x/y` rate check repeated that mistake in miniature.** Written first against the `(failed, n)`
  columns of the results CSVs alone, it reported 6 of `memo.md`'s 16 fractions as unbacked — there are
  only 13 distinct count pairs in those CSVs, and rates like `0/2000` and `360/360` are aggregates
  that live in the saved text logs instead. Widened to accept a verbatim appearance in any saved log,
  it reports nothing on either report it guards. The same class of defect twice: a check whose false
  positives are its output is a check that gets switched off.
- **A check that flagged its own source.** The "no absolute path leaks into a committed artefact" test
  failed on `tests/test_submission.py`, because the file contained the literal it was searching for.
  Caught by running it; the needle is now assembled at runtime, which is ugly enough to be honest
  about in a comment.
- **`importlib.util.find_spec` without `import importlib.util`.** `validate.sh`'s offline fallback
  crashed with `AttributeError: module 'importlib' has no attribute 'util'` the first time that path
  actually executed. It only executed because the sandbox has no reachable package index — the
  degraded path is exercised on every run here, which is the one advantage of a hostile environment.
- **A plotting import at module scope** made `--tables-only` and `--no-plots` require matplotlib. Fixed
  by moving the shared loaders into `task1/experiments.py` and deferring the plot imports, and
  `matplotlib>=3.8` was added to `requirements.txt`.
- **A hand-written arithmetic comment in a replacement test was wrong** (`9,867.40`), while the
  assertion itself was right. A comment that narrates arithmetic is load-bearing in an audit whose
  central finding is a test written from an implementation, so it was corrected.

### 3.4 The wrong prediction that was worth more than a right one

`task1/PREDICTIONS.md` predicted that a dense per-check reward would produce a specific exploit;
measured, that arm scored 3 of 4 sub-predictions and the mechanism was not what the prediction said. The
useful part was the diagnosis: aligning a reward's argmax is not the same as aligning its gradient near
the argmax. That produced a second pre-registered arm, `shaped = 0.5·dense + 0.5·honest`, which scored
6 of 6 and lands within 0.00275 of the honest baseline held out. A prediction that fails informatively
is why the register is written before the run rather than after it.

### 3.5 Environment and tooling friction, for completeness

`cat -A` is not available on macOS; a regex over a PDF returned a page count of 0 where the file
reader's page parameter returned 9; the mutation-matrix JSON schema was guessed wrong twice
(`KeyError: 'candidates'`, then `'suites'`) instead of being read first; a bare `mktemp -d` fails under
this sandbox, which is also — separately and genuinely — the Task 3 finding D8. None of these changed a
result. They are listed because "the AI wrote it and it ran first time" would be false.

### 3.6 Two from the integration pass

- **Three "compressions" of the memo that compressed almost nothing.** Asked to hit the two-page
  target, the model reworded — 2,240 words to 2,148 to 1,806 — and the file still rendered to four
  pages, then three. What worked was measuring the ceiling first (about 1,200 words at 11pt with 1in
  margins, from a throwaway reportlab estimator kept out of the repository because `reportlab` is not
  in `requirements.txt` and cannot be installed here) and then deleting whole clauses, one worked
  example and one table row. Final: 1,517 words, two pages at 10pt/0.75in. The lesson is narrow and
  practical — asking a model to shorten prose gets paraphrase; asking it what to *delete* gets cuts.
- **A near-miss on the kit README.** The submission README replaces the starter kit's at the root
  path, and `task2/HYPOTHESES.md` cites that file twice as the source of what was known before
  scouting. Overwriting it would have left two dangling citations in a pre-registration document.
  Caught by grepping for references before the write, not by noticing while writing; the kit README is
  preserved verbatim as `KIT-README.md` and both citations now point there.

### 3.7 One from the runtime pass

- **The first two speedups on offer would both have changed the results.** Asked to bring the
  documented reproduction time down from about a quarter of an hour, the model's opening proposals
  were to cut the seed count and the step count, and then — when told the experiment's shape was
  fixed — to vectorise sampling across a batch of tasks. The first is not an optimisation, it is a
  smaller experiment. The second is subtler and worse: drawing a whole batch's tokens in one
  `Generator.random(size=...)` call consumes the same doubles in a different order, so every sampled
  sequence changes, every table changes, and every decimal in the report would have had to be
  rewritten — a renumbering that would look, from outside, exactly like fabrication. What shipped
  instead only removes arithmetic that was being repeated: the next-token distribution depends on
  `(previous token, position, task)` and there are 72 of those per task, so `task1/fastpol.py`
  tabulates them once per policy snapshot and keeps one long-lived snapshot of the frozen reference
  instead of rebuilding it at every checkpoint. The guard is that the claim is testable rather than
  argued — `task1/tests/test_fastpol.py` asserts equality of the tables, the sampled sequences, the
  generator's own bit state and every field of `evaluate` with `==` and not with a tolerance, and the
  end-to-end version is that a full retrain returned 43 of the 71 files in `results/task1/`
  byte-identical, the rest differing only in their wall-clock columns.

## 4. AI suggestions I rejected

- **Weakening a replacement test when the reference solution failed it.** Four of the 25 Task 3
  replacement tests fail against `task-review/after/pricing.py`. The path of least resistance is to
  decide the test was too strict. All four trace to a sentence in `instruction.md` written specifically
  to settle the case they check, so none was changed; the failures *are* the finding, and the audit
  brief asks for exactly that. The one adjustment made in that area went the other way — an assertion
  helper that was too strict was loosened, and only after a negative control showed it would reject a
  correct submission.
- **Editing the frozen `task2/FINDINGS.md` to repair the under-determined claim.** Tempting, and it
  would have made the report cleaner. It would also have destroyed the only evidence that the black-box
  work preceded the source read. The correction lives in `task2/RECONCILIATION.md` §6 instead.
- **Reporting the Task 2 rates as replication.** Every rate is 0.000 or 1.000 and the model is
  deterministic, so repeating a prompt is not a second sample. The write-up says so explicitly, and the
  z-tests are labelled as testing the draw of prompt *instances* from the generators rather than the
  model's output. An earlier draft read as though 8,975 trials were 8,975 independent observations.
- **Adding experiments in Section 5.** The brief says not to unless one is needed to correct a verified
  problem. Two small tools were added (`tools/trace_numbers.py`, `tools/sizing.py`); both check numbers
  already collected and neither produces a new result.
- **Keeping `PLAN.md` in the submission.** It is working scaffolding, not a deliverable, and it stays in
  the parent directory.
- **Duplicating the per-task suites into a root `tests/`.** The root suite checks the properties no
  per-task suite can see — that the deliverables exist, that both SHA manifests verify, that report
  numbers still trace, that declared dependencies cover the imports — rather than re-running Task 1's
  tests under a second name.
- **Letting `validate.sh` report success for a step it could not run.** `pip install -r
  requirements.txt` cannot reach an index from here, and the first draft treated the fallback to
  `--system-site-packages` as equivalent. It is not: the one thing that step is supposed to prove is
  that the declared dependencies are sufficient *and installable*. The script now names every
  substituted step in its closing summary, and the README says plainly that this command was never
  executed in the environment the work was done in.
- **Trimming the memo by dropping the rejected hypothesis or the uncertainty section.** Both are
  explicitly required by the brief, and the rejected hypothesis is the part that shows the
  pre-registration was not retro-fitted. What went instead was a worked example, a secondary mechanism
  finding, and one table row — content that was supporting rather than required.

## 5. An honest assessment of where the AI helped and where it did not

It is very good at the mechanical middle of this work: writing a harness that logs every field needed
later, building a 17-candidate mutation matrix, re-deriving 18 claim rows from a log, holding a paired
control design fixed across 15 prompt families. Work that is tedious, repetitive and precise is where it
earns its place, and most of the artefacts here would not exist at this scale without it.

It is unreliable in exactly the ways the reports document. It will state a cardinality without counting.
It will round twice. It will assert that a control arm rules out an alternative without checking that the
control *could* have failed. It will write a sentence more confident than the evidence licenses, and the
sentence will read well, which is what makes it dangerous rather than merely wrong. Every safeguard in §2
exists because the model failed in that specific way at least once.

The pattern worth extracting: **the model's errors were almost never in the code and almost always in the
prose about the code.** The harnesses were correct; the claims made about their output drifted. So the
verification effort went there — into `verify.py`, `trace_numbers.py`, `sizing.py` and the negative
controls — rather than into re-reading drafts.

## 6. What a reader should still distrust

The numbers are checkable and I have mechanised the checks, so the residual risk is not arithmetic. It is
**shared misconception**: `task2/verify.py` re-scores every trial with independently written scoring code,
which catches transcription and indexing errors but not a misunderstanding that both implementations
share, and the same is true of the Task 3 replacement suite and my reading of `instruction.md`. It is
also **scope**: Task 2's claims hold on the prompt families the generators sample and no further, and the
Task 1 calibration is against a toy environment whose rates are far from a real model's. Both limits are
stated in the reports rather than left for a reader to discover.



