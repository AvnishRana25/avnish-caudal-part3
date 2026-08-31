# Caudal AI Labs — Research Internship Assessment, Part 3

Three self-contained pieces of work on the same theme: **what a reward signal or a test suite
actually measures, as opposed to what it was meant to measure.**

| | Task | Deliverable |
|---|---|---|
| 1 | Train a policy with REINFORCE on a constrained-generation environment, then break its reward on purpose and repair it | [task1-report.md](task1-report.md) |
| 2 | Find the behavioural weaknesses of a deterministic mock model black-box, then compare against its source | [memo.md](memo.md) |
| 3 | Audit a task bundle intended for RL training and decide whether it can ship | [review.md](review.md) |

Everything runs on a laptop CPU. No API keys, no network, no GPU.

## Purpose

The three tasks share one question and answer it three ways.

**Task 1** asks what happens when the reward and the verifier disagree. A linear-softmax policy (392
parameters, six embedding tables) is trained by REINFORCE with a group-mean baseline on `toy_env.py`,
where a task is four simultaneous constraints and under 1% of base-policy samples pass. Seven arms
were run at 5 seeds and seven more at 3, each arm's outcome **predicted in writing before it ran**
([task1/PREDICTIONS.md](task1/PREDICTIONS.md)) and scored afterwards
([task1/OUTCOMES.md](task1/OUTCOMES.md)): 24 of 26 checkable predictions correct, one partly right,
and the one outright miss is the most informative result in the report.

**Task 2** asks what a model's failures look like from outside. 8,975 probe trials over 15 prompt
families and 18 pre-registered matched comparisons, with the hypotheses frozen
([task2/HYPOTHESES.md](task2/HYPOTHESES.md)) before any probe ran and the seven black-box artefacts
SHA-256'd before `mock_model.py` was opened. Three of the source's six labelled weaknesses were found
black-box, three were missed, and three it does not label were found anyway; the reconciliation says
which and why ([task2/RECONCILIATION.md](task2/RECONCILIATION.md)).

**Task 3** asks whether a graded criterion pays for the behaviour it claims to. 25 replacement tests
derived from the instruction alone, plus a 17-candidate mutation matrix. The reference solution fails
4 of the 25, two of the six shipped tests assert behaviour the instruction forbids, and a 21-line
hardcoded lookup table scores full marks. Verdict: **do not ship**, with five local edits that fix it.

## Environment requirements

- **Python 3.10 or newer** (`sys.stdlib_module_names` is used by the repository test suite). The
  recorded runs used **Python 3.13.1** on `macOS-26.4.1-arm64-arm-64bit-Mach-O`, single-threaded, no
  GPU — see the `environment` key of any `results/task1/meta_*.json`.
- `numpy>=1.26` — required. `matplotlib>=3.8` — required for figures only; every driver takes
  `--no-plots`. `pytest>=8.0` — optional: `tools/pytest_fallback.py` runs the same test files with a
  minimal collector and reports the same counts.
- `shasum` (macOS/BSD) or `sha256sum` for the two hash manifests. Nothing else.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run **from the repository root with `PYTHONPATH=.`**, which is what puts
`toy_env`, `mock_model` and the three task packages on the import path.

## Run commands

### Core reproduction — one command

```bash
./validate.sh
```

Builds a throwaway virtualenv, installs `requirements.txt` into it, puts it first on `PATH`, and
runs eight steps through it: the kit's own smoke checks, the frozen black-box manifest, the number
traces, all 116 tests, the **Task 1 core experiment retrained from scratch** (seven reward-hacking
arms × five seeds × 600 steps, K=8, batch 8, train and held-out evaluation, the divergence table and
the collapse check), Task 2's full grid rebuild, Task 3's five-step audit, and both hash manifests.
Every headline claim in the three reports comes back out of that run.

| command | what it retrains | measured wall time |
|---|---|---|
| `./validate.sh` | Task 1's seven reward-hacking arms (5 seeds, 600 steps) | **124 s ≈ 2.1 min** |
| `./validate.sh --extended` | the above **plus** the seven-arm optimiser sweep of `task1-report.md` §8 (3 seeds) | **155 s ≈ 2.6 min** |
| `./validate.sh --quick` | nothing — Task 1's tables and figures are rebuilt from the committed curves | **23 s** |

Measured on Python 3.13.1, numpy 2.5.0, `macOS-26.4.1-arm64-arm-64bit-Mach-O`, single-threaded, no
GPU, no network. `--venv DIR` chooses where the environment is built.

Without `--extended`, the §8 sweep is **not retrained**: its committed `curves_fa_*.csv` are read and
its table and figures rebuilt from them, and the run's own summary says so in the "steps substituted
or skipped" block. Nothing else in the repository is served from cache.

### Extended analysis

```bash
./validate.sh --extended
```

or, for the one study on its own:

```bash
PYTHONPATH=. python3 -m task1.failure_analysis --seeds 0,1,2
```

Seven optimiser configurations — five learning rates plus the two dropped-normalisation arms — at
three seeds, 32.77 s. `task1-report.md` §8 interprets them. Everything else in the repository
(the seed analysis, the KL arms, the control condition, the repair comparisons, the
finite-difference gradient check, Task 2's controlled probes and confidence intervals, Task 3's
mutation matrix and replacement suites) is part of the core run, not of this.

### Task 1 — REINFORCE, reward hacking, repair

```bash
PYTHONPATH=. python3 -m task1.reward_hacking --seeds 0,1,2,3,4
```

97.83 s. This is the command `./validate.sh` runs for Task 1; on its own it writes
`results/task1/{base_rates,curves_*,summary_*,hacking_table,collapse_check}.csv`, the 14
`meta_*.json` and 23 of the 25 PNGs.

Add `--tables-only` to rebuild every table and figure from the saved curves without retraining, or
`--no-plots` to skip matplotlib entirely.

### Task 2 — black-box probing of `MockModel`

```bash
PYTHONPATH=. python3 -m task2.verify
```

Rebuilds the whole 8,975-trial grid into a temporary log, replays every logged trial, re-scores each
one with independently written scoring code, and checks all 18 published claim rows against the
result. The full pipeline that produced the committed log, and the source-informed pass that followed
the freeze:

```bash
PYTHONPATH=. python3 -m task2.probes && PYTHONPATH=. python3 -m task2.analyse
```

```bash
PYTHONPATH=. python3 -m task2.postsource
```

### Task 3 — evaluation-bundle audit

```bash
./task3/reproduce.sh
```

Five steps: the bundle's own `run.sh` against both versions, the negative controls on the audit
tooling, both suites against both versions, the mutation matrix, then `shasum -a 256 -c` of the ten
deterministic artefacts.

### Tests

```bash
PYTHONPATH=. python3 -m pytest task1/tests task2/tests task3/tests tests -q
```

**116 tests: 104 across the three task suites** (66 Task 1, 25 Task 2, 13 Task 3) **and 12
repository-level checks** in [tests/test_submission.py](tests/test_submission.py). Without pytest:

```bash
PYTHONPATH=. python3 tools/pytest_fallback.py tests -v
```

### Integrity checks, individually

```bash
shasum -a 256 -c results/task2/blackbox_frozen.sha256
```

```bash
PYTHONPATH=. python3 tools/trace_numbers.py memo.md results/task2
```

```bash
PYTHONPATH=. python3 tools/sizing.py
```

## Expected outputs

| Command | Expect |
|---|---|
| `python3 toy_env.py` | `base pass rate (train) : 0.0063`, `base pass rate (heldout): 0.0063`, `satisfiable tasks: 250/250` |
| `python3 -m task1.reward_hacking` | two 7-row arm tables — `baseline`'s last curve point is 0.7415 held-out (`heldout_pass_end`, n=16 per task) and its final evaluation 0.7384 (`final_heldout_pass`, n=64), `flawed` 0.0000 on both with KL 16.607 and `diverged YES` — plus `results/task1/*.csv` and `*.png` |
| `python3 -m task1.failure_analysis` | a 7-row table over the injected hyperparameter mistake, and `results/task1/failure_analysis.csv` |
| `python3 -m task2.verify` | five checks, `18/18` claim rows, exit 0 |
| `./task3/reproduce.sh` | `13 passed`, both suites' exit codes, then ten `OK` lines and `task3 reproduce: OK` |
| `shasum -a 256 -c results/task2/blackbox_frozen.sha256` | **7 OK** |
| the test suites | `116 passed` |
| `./validate.sh --quick` | eight step banners, then `validate.sh: OK` |

Saved results, all committed: **`results/task1/` 71 files** (32 CSVs, 14 JSON, 25 PNGs),
**`results/task2/` 10 files** (the 8,975-trial log and the source-informed log, two CSVs, five text
logs, the frozen manifest),
**`results/task3/` 13 files** (per-test JSON and text for both suites against both versions, the
mutation matrix, the manifest). Reruns are byte-identical wherever a wall clock is not involved:
Task 3's ten deterministic artefacts carry no timestamps and their staged absolute paths are scrubbed
to `<STAGE>`/`<ROOT>`, and a full Task 1 retrain (`./validate.sh --extended`, all 14 arms) rewrote all 71
files with 43 coming back unchanged — the 28 that differ are the `curves_*.csv` and `meta_*.json`,
which carry the `wall_s` and `wall_seconds` fields.

## Repository structure

```
README.md            this file            KIT-README.md   the starter kit's README, preserved
task1-report.md      Task 1 report        memo.md         Task 2 memo (2 pages)
review.md            Task 3 review        AI-USAGE.md     how AI was used, and where it was wrong

task1/   algo.py rewards.py train.py fastpol.py experiments.py reward_hacking.py
         failure_analysis.py plots.py
         PREDICTIONS.md (pre-registered) OUTCOMES.md (scored) POSTHOC.md   tests/ 66 tests
task2/   probes.py generators.py scorers.py harness.py verify.py analyse.py scout.py postsource.py
         HYPOTHESES.md (pre-registered) FINDINGS.md (frozen) RECONCILIATION.md DATA-ORDER.md
         tests/ 25 tests
task3/   run_suite.py _exec_suite.py mutants.py reproduce.sh replacement_tests/ (25 tests)
         RESULTS.md REQUIREMENT-MATRIX.md DISAGREEMENTS.md FAIL-TO-PASS.md   tests/ 13 tests
tools/   pytest_fallback.py  trace_numbers.py  sizing.py
tests/   test_submission.py — 12 repository-level integrity checks
results/ task1/ task2/ task3/ — every number in every report comes from here
validate.sh          the eight-step clean-environment procedure

unmodified kit files: toy_env.py  mock_model.py  corpus/  tasks/  task-review/  Makefile  .gitignore
```

Each task's report names its own supporting documents; the three `*.md` files at the root are the
deliverables and are readable on their own.

## What was completed

- **Task 1 — complete.** 14 arms, 5 seeds for the reward-hacking study and 3 for the failure
  analysis; training, held-out and KL curves; the flawed reward, its predicted exploit, its observed
  exploit, the reward/verifier divergence, the repair, the collapse check, and the injected
  hyperparameter mistake. Total measured wall time 130.60 s ≈ 2.2 min (97.83 s for the seven
  reward-hacking arms, 32.77 s for the seven failure-analysis arms).
- **Task 2 — complete.** 8,975 trials, 15 prompt families, 18 matched comparisons, one hypothesis
  pre-registered as likely false and rejected on 2,000 trials, black-box-versus-source
  reconciliation, and a costed data order with a primary success metric and four regression gates.
- **Task 3 — complete.** Requirement-to-test map, nine disagreements, the `fail_to_pass` and
  `pass_to_pass` analysis, 25 replacement tests, both suites against both versions, the reference
  solution's four failures, the verdict, and the contributor note.
- **Integration — complete.** This README, `AI-USAGE.md`, the 12-test repository suite, and
  `validate.sh`.
- **Not attempted: the optional fourth task** (the task-validator over `tasks/`, and the
  guidelines-compliance option over `corpus/guidelines.md`). It is optional in the brief, and the
  three required tasks were taken as far as the evidence allowed instead. Nothing in `tasks/` or
  `corpus/` was modified.

## Known limitations

**Wall-clock figures are the one class of number a rerun replaces.** `./validate.sh --extended`
retrained all 14 Task 1 arms and 43 of the 71 files in `results/task1/` came back byte-identical,
including every PNG and every table; the 28 that changed are the `curves_*.csv` and `meta_*.json`,
which carry per-step and per-arm timings. So the timings quoted in `task1-report.md` §10 describe the
recorded run and will not match a rerun on other hardware, while everything else will. The repository
suite treats those literals as stated derivations for that reason, which means it does not verify
them — the honest statement is that they were measured once, on the machine named in the report.

**Reproduction, honestly.** `pip install -r requirements.txt` was **never executed in the environment
this was written in** — no package index is reachable from it. `validate.sh` runs it first, and when
it fails, rebuilds the virtualenv with `--system-site-packages`, checks that the three declared
dependencies are importable, and prints the substitution in its closing summary rather than passing
silently. The same environment has no `pytest`, so the recorded test runs are
`tools/pytest_fallback.py`; it is deliberately restricted to plain `test_*` functions and plain
asserts so both runners collect the same tests and report the same counts.

**`./task-review/run.sh after` and `make check` fail here, and two of the reasons are findings.** The
bundle's runner does not guard `WORK="$(mktemp -d)"` under `set -u` without `-e`, so a failed `mktemp`
degrades into copying into `/` and running the tests against the current directory (D8), and
`config.json` pins no runner version with no requirements file in the bundle (D9). On a machine where
`mktemp` succeeds and pytest is installed, `run.sh after` prints `6 passed`. Both are recorded
verbatim in `results/task3/raw/run_sh-{before,after}.txt`, which are excluded from the Task 3 hash
manifest because they embed a random `mktemp` path.

**The memo's two-page target is a measured property of a particular render.** 1,517 words: two pages
at 10pt with 0.75in margins, three at 11pt with 1in margins. Cutting to two pages at 11pt would mean
dropping required content, so the length was set by what the brief asks the memo to contain.

**Scope of the Task 2 claims.** Every measured rate is 0.000 or 1.000 and `MockModel` is
deterministic, so repeating a prompt is not a second sample: the confidence intervals and z-tests
address the draw of prompt *instances* from the generators, not the model's output, and the claims
hold on the 15 sampled prompt families and no further. Two of the three missed weaknesses are
thresholds on prompt scalars the task never names, which is exactly the class a family-based design
does not reach.

**One frozen claim is under-determined by its own data.** `task2/FINDINGS.md` §H3c attributes the
JSON total to the first run of digits in the prompt; the source computes the sum of every integer, and
249 of 360 prompts contained no integer while the rest contained exactly one, so the sample cannot
separate the two rules. The frozen file is not edited — that would destroy the evidence that the
black-box work preceded the source read — and the correction lives in `task2/RECONCILIATION.md` §6.

**Four replacement tests fail against the reference solution on purpose.** They are derived from
`instruction.md`, not from the implementation, and each traces to a sentence written specifically to
settle the case it checks. Not weakening them is the Task 3 finding.

**Task 1's numbers are not portable.** One toy environment, one 200/50 split, one 392-parameter
policy class, KL tested at two β values, and a proxy reward whose argmax scores exactly 0 on the
objective — blatant by construction. The mechanisms generalise in form; the specific numbers do not.
Held-out rates swing by about ten points on the seed alone, which is why every arm reports its seed
spread rather than a single number.

**What a reader should still distrust** is set out in `AI-USAGE.md` §6: the residual risk is not
arithmetic — the checks are mechanised — but a misconception shared between an implementation and the
independent check written against it.
