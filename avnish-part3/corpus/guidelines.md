# Caudal AI Labs: Task Authoring and Review Guidelines (excerpt)

Every clause has a stable ID. Retrieval systems must return the ID.

## G1. Grading integrity

**G1.1** A correct solution must never score 0. A defect that can cause this is a BLOCKER and
never ships.

**G1.2** A wrong solution must never score 1. A grader that passes on an empty patch is a
BLOCKER.

**G1.3** Test identifiers recorded in `config.json` must be stable across runs. Identifiers
containing timestamps, dates, GUIDs, process ids, temporary paths or hostnames are
non-deterministic and are a BLOCKER.

**G1.4** A non-deterministic identifier must never be "fixed" by truncating it to a bare class
or file name. Doing so makes the identifier match any test in that scope, so the report turns
green while the grader stops testing the change. If no stable prefix exists, the task requires
recapture, not repair.

**G1.5** Graders must not depend on wall-clock time, unseeded randomness, network latency, or
host CPU count. Timing assertions must use an injected clock or recorded sleep calls.

**G1.6** Deliberate randomisation inside a test (for example randomised fixture selection as an
anti-reward-hacking measure) is legitimate design and must be preserved. The defect is that it
is unseeded. Seed it; do not delete it.

**G1.7** The reward file must contain 1 for success and 0 for failure. Writing a shell exit
status directly inverts the reward.

## G2. Verification protocol

**G2.1** The oracle must be run twice, in separate processes, and both runs must return 1. A
single run cannot detect non-determinism; this is a logical impossibility, not a process gap.

**G2.2** A NOP (empty-patch) run must be executed and must return 0.

**G2.3** `FAIL_TO_PASS` is defined empirically as `passed(oracle) − passed(NOP)`;
`PASS_TO_PASS` as `passed(oracle) ∩ passed(NOP)`. Do not hand-author either set.

**G2.4** Normalise test identifiers before differencing the two runs, or non-determinism will
masquerade as a regression.

**G2.5** Verification expires. A task verified at authoring time is not verified today if
anything in its environment resolves against a mutable source. Re-verify before every delivery.

**G2.6** Re-verify on the architecture the customer will run. A task that builds on arm64 and
not on amd64 is broken for the customer, and static screening cannot see this.

**G2.7** A green oracle establishes only that the task is solvable. It establishes nothing
about determinism, grader strength, or instruction coverage.

**G2.8** A model failing a task is not evidence that the task is defective. Hard tasks are the
product; frontier-model failure is the expected outcome and carries no information about task
quality.

## G3. Test quality

**G3.1** Every requirement stated in `instruction.md` must map to at least one assertion, and
every **fail-to-pass** assertion must trace back to a stated requirement. An assertion with no
requirement is a hidden requirement and makes the task unsolvable-by-design. Pass-to-pass tests
are exempt: they assert pre-existing behaviour the instruction has no reason to restate.

**G3.2** Fewer than ten fail-to-pass tests is thin coverage. This is a MAJOR finding and is
fixable by adding real tests, never by rejecting the task.

**G3.3** An added test counts only if it flips 0 → 1 between the NOP run and the oracle run. A
test that never failed is not fail-to-pass coverage.

**G3.4** Added tests must exercise behaviour the golden patch actually changed. Read the patch,
list the behaviours it alters, write one test per behaviour.

**G3.5** Templated test names are rejected: `test_1`, `test_basic`, `test_works`, `test_foo`,
`test_case`. A name must state the behaviour and the expected outcome.

**G3.6** Vacuous assertions are rejected: `assert True`, `is not None`, a bare
`assertIsInstance`, and smoke-import-only tests. They pass regardless of the fix.

**G3.7** Near-duplicate test bodies are padding. Parameterise instead of copy-pasting.

**G3.8** `PASS_TO_PASS` must not be empty. Without it there is no regression cover and a
solution can pass by breaking unrelated behaviour.

**G3.9** An oversized `PASS_TO_PASS` set imports every flake in the repository into your task.
Prefer the suite that actually guards the changed area.

**G3.10** Test coverage that never reaches the code the golden patch changed is a MAJOR
finding, even when the suite is large and green.

## G4. Instructions

**G4.1** Instructions state WHAT must be true, never HOW to implement it. Prescribing the
implementation strategy, the internal helper to edit, or the line number to edit it at is
invalidating. Naming the public entry point under test is required, not prescriptive.

**G4.2** Instructions must not reference test file paths, test names, or the verifier's
internals. Pointing the agent at the tests is leakage.

**G4.3** Instructions must not contain authoring residue: `TODO`, `FIXME`, `<placeholder>`,
`describe the repository here`, or an unfilled template heading.

**G4.4** Success criteria must be observable behaviour, not "the tests pass".

**G4.5** Line-number references drift as soon as any edit lands above them and must never
appear in an instruction.

**G4.6** Every constraint in the instruction, meaning counts, bounds, caps, ordering and error behaviour,
must have a corresponding assertion. Requirements such as "at most 5 seconds" or "with jitter"
are the ones most often stated and never tested.

## G5. Environment

**G5.1** The verifier runs with `network_mode = "no-network"`. Any package installation,
download, or registry access at verification time is a BLOCKER. Install at build time in the
Dockerfile.

**G5.2** Pinned `apt` package versions expire when the distribution bumps them, turning a
working task into a build failure on a timer. Unpin, or pin the base image by digest and use a
snapshot repository.

**G5.3** Module and path resolution must work from the directory the runner actually starts in.
Monorepo tasks fail here most often.

**G5.4** `[environment]` uses `network_mode = "public"`; `[agent]` uses `"allowlist"` with an
explicit `allowed_hosts`; `[verifier]` uses `"no-network"`. These are set per block and must
not be stripped.

**G5.5** Resource fields must be present and within limits: `cpus` 2 or 4, `memory_mb`
between 2048 and 16384, `storage_mb` between 5120 and 10240, `gpus` 0, and
`build_timeout_sec` no more than 1800.

## G6. Bundle structure

**G6.1** Implementation changes belong in `solution/golden.patch`; tests belong in
`tests/tests.patch`. A golden patch that contains test files is a split error and a BLOCKER.

**G6.2** `solution/solve.sh` applies the golden patch and must restore the solved state
without network access.

**G6.3** A solution larger than strictly necessary is acceptable, provided it satisfies the
instruction and the tests enforce that. The oracle exists to prove solvability.

**G6.4** `runs/` is never included in a re-upload. The archive must unpack directly to
`instruction.md`, `task.toml`, `environment/`, `solution/`, `tests/`.

## G7. Metadata

**G7.1** `category`, `subcategory`, `difficulty_explanation` and `source` must be accurate; the
packaging review cross-checks them against the task content.

**G7.2** `difficulty_explanation` must state why the task warrants its tier, in specifics.

## G8. Verdicts

**G8.1** Only a defect that cannot be repaired within the task bundle is **Not Fixable**. In
practice that means the fault lies in the source PR itself, or the only route to a sound task
would reduce scope.

**G8.2** `Dockerfile`, `run_script.sh`, `setup_env.sh`, `test.sh` and `config.json` are all part
of the bundle and all editable. A defect in any of them is Fixable.

**G8.3** Scope may be expanded, by adding tests for example, but never reduced.

**G8.4** Before declaring Not Fixable, state which bundle files you attempted to change and why
the repair does not hold.

**G8.5** Severity (BLOCKER / MAJOR / MINOR) is independent of Fixable / Not Fixable. Almost
every BLOCKER is repairable inside the bundle.

## G9. Reviewing

**G9.1** A clean static screen means very little. The screen narrows what to read; it does not
replace reading.

**G9.2** Read in this order: the source PR (for intent), the golden patch (for what changed),
the *bodies* of the fail-to-pass tests (a name gives the topic, only the body gives the
assertion), then the instruction.

**G9.3** Verify a heuristic before reporting it. Static screens produce candidates; runtime
produces verdicts.

**G9.4** An auto-fixer that always succeeds is more dangerous than the bug it repairs. A
repair tool must refuse when it cannot repair correctly.
