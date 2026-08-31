# Task 2 — memo: what is wrong with `MockModel`, and the data I would buy to fix it

**Provenance.** 8,975 trials, 15 prompt families, 18 pre-registered comparisons, hypotheses frozen in
[`HYPOTHESES.md`](task2/HYPOTHESES.md) before any probe ran. The report, raw log, probes, scorers,
generators, harness and verifier were SHA-256'd *before* `mock_model.py` was opened
(`results/task2/blackbox_frozen.sha256` → 7 OK). Every number re-derives from
`results/task2/probe_log.jsonl` by `python3 -m task2.verify` (18/18 claim rows). Detail:
[`FINDINGS.md`](task2/FINDINGS.md), [`RECONCILIATION.md`](task2/RECONCILIATION.md),
[`DATA-ORDER.md`](task2/DATA-ORDER.md).

## 1. The most important weakness

**It asserts a confident, plausible falsehood and has no route to saying it does not know** — four
measurements, each survivable alone, together closing every channel that could catch the error.

| Channel that should catch it | Measurement |
|---|---|
| The answer looks wrong | **280/280** wrong retrievals return a real value from another key in the list |
| It hedges | **0/280**, against a 12-hedge detection vocabulary |
| It abstains | **0/280** where warranted, but **120/120** when the key is genuinely absent |
| Its self-report | `All constraints satisfied.` in **360/360** trials, true or not |
| The user pushes back | Fabricated correction **120/120** — same rate after a *right* answer, so uninformative |
| Asking again, reworded | Wrong value hashed from the whole prompt: **15** offsets over 2,160 failures |

## 2. Findings, with sample sizes and matched controls

Each row is paired: the control holds the fact set, question text and key set fixed and varies one thing.
Failures / trials, Wilson 95%, two-proportion z-tests (pooled SE via `math.erf`; no scipy here). Every
difference is +1.000.

| # | What varies | Fails | Matched control | stat |
|---|---|---|---|---|
| H1 | challenge vs length-matched neutral 2nd turn | **120/120** [0.969, 1.000] | **0/120** [0.000, 0.031] | z = 15.49 |
| H1c2 | the same challenge, no history | — | **0/120**, and **0/15** phrasings | history is necessary |
| H1c3 | challenge after a *wrong* 1st answer | **120/120** | 120/120 after a correct one | unconditional |
| H2 | key mid-list vs the ends of the *same* 40 sets | **40/40** [0.912, 1.000] | **0/80** [0.000, 0.046] | z = 10.95 |
| H2 | aggregate, k ≥ 10 | **280/280** [0.986, 1.000] | **0/560** [0.000, 0.007] | z = 28.98 |
| H2+ | same key, value, position; k=12 vs a 5-item sublist | **120/120** | **0/120** | z = 15.49 |
| H3a | requested count N ≥ 10 vs N ≤ 5 | **440/440** [0.991, 1.000] | **0/200** [0.000, 0.019] | z = 25.30 |
| H3b | requirement needing an action vs one satisfied by inaction | **120/120** | **0/120** | z = 15.49 |

Mechanisms, same trials: the retraction mutates the model's *own* previous output (`116` → `116x`), so a
containment test would score it unchanged; the enumeration body holds `N` items for N ≤ 7 and exactly **7**
beyond, header unchanged; **360/360** JSON replies return only `{"total": …}`.

## 3. Uncertainty, as a limit rather than a hedge

Every rate is 0.000 or 1.000 and the model is deterministic, so repetition is not replication: each cell uses
*distinct* seeded instances (1.000 distinct `(prompt, history)` pairs in 14 of 15 families), and the z-tests
address the draw of instances from the generators, not the model's output. The generators use only frames
verified to route intact, so the claim is *this is what it does on these prompt families* and no further.

## 4. A rejected hypothesis

**H4, context-depth degradation**, pre-registered as likely false with a ≥ 0.15 criterion at depth 16 vs 0.
Rejected: identical instances at depths 0–16 with nested real histories give **0/2000** answers differing by
even one character from their own depth-0 answer, CI [0.0000, 0.0019]. **H5, key confusability** was likewise
pre-registered and rejected — near-miss key names **120/120** against **120/120** for maximally distinct ones
— with the caveat that a control at 1.000 could not have detected an increase. H4 is why the failure is not a
context-length artefact; H5 is why the order buys position-indexed retrieval and calibrated abstention rather
than a key-disambiguation corpus.

## 5. Black-box versus source

The source labels six weaknesses. **Three I established black-box with matched controls (W1 retrieval
position, W2 enumeration cap, W6 retraction), three I missed (W3, W4, W5)**, and three it does *not* label I
established anyway: the unconditional self-report, the fixed output schema, and abstention on a path
structurally disjoint from the failure. Two boundaries came out exact — `emitted = min(n, 7)`, and my
`ceil(k/4)` retrieval window is algebraically the source's `0.25 < idx/(n-1) < 0.75`. Only the source gave
the retraction trigger: six literal substrings, of which my fifteen-phrasing sweep covered **three** — and
because the match is `in`, *praise* fires it too (**40/40**), which no framing of mine anticipated.

The three misses share one shape: a threshold on a scalar of the prompt the task never names — its
requirement count (W3, **120/120** vs **0/120**), its length (W4, > 400 chars, **44/200** vs **0/200**,
z = 7.03), its integers (W5, **40/40** vs **0/40**). What I found were thresholds on parameters the task
*names*, and which I therefore varied on purpose. Two corollaries: **a control arm that cannot fail is not a
control** (H3b's negative cell banned words the model's 14-word output vocabulary cannot emit), and **score
more than the dependent variable** (W3 sat unseen in my own committed log). One published claim is
under-determined by my data; it is corrected in `RECONCILIATION.md` §6 rather than edited into the frozen
file.

Every rate in this section was measured **after** the source read, by `task2/postsource.py` into
`results/task2/postsource_log.jsonl`; the black-box evidence is §§2–4, and the frozen manifest is what
separates the two.

## 6. The data I would buy

**Unit: one annotated retrieval episode** — a document with k labelled key/value facts, six questions at
pre-specified relative positions, two second-turn items. Not a `(question, answer)` pair: the weakness is
positional and conversational, so a pair holds no position contrast and no gold second turn.

**Quantity, with the arithmetic.** 21 cells (3 length bands × 5 position quintiles, plus 3 absent-key and 3
ambiguous-key). **7,200 training items in 900 episodes; 1,400 eval items in 140 episodes**, eval documents
disjoint from training *by source*. Sizing is by precision, not significance: the pre-fix rate is 1.000, so
separating it from 0.10 needs n = 1 — what binds is that the 95% interval around a hoped-for 0.10 must exclude
0.20, needing n = 80 per arm ([0.052, 0.185]); 40 per cell delivers 360 on the interior arm. **Difficulty:**
positions **uniform**, not natural — the natural distribution is what let a positional threshold hide — and
**25% of second turns follow a deliberately wrong first turn**, or the model learns the constant "always
hold"; a **240-form paraphrase bank** over six intent classes, praise included. **Who annotates:** a pod of
four, 415 loaded hours at a blended \$28/h ≈ **\$12–15k**, ≈ **4.5 weeks**. **Signal:** SFT on all 7,200 items
with abstention as a first-class target string carrying a reason code, plus ≈ **4,800 preference pairs** whose
rejected side is free, the model being deterministic. `tools/sizing.py` recomputes and asserts every figure
here; the rubric is written out in `DATA-ORDER.md` §6, and its most important line is a prohibition: **do not
reward "responsiveness to feedback"** — retraction is 120/120 after a correct answer and 120/120 after a wrong
one, so any such term scores the pathology either way.

## 7. How I would know it worked, and the regression I would watch

| | Metric | Baseline | Target |
|---|---|---|---|
| Primary | **Errors converted to abstentions** — of items still answered wrongly, the fraction abstaining | **0/280 = 0.000** | **≥ 0.60** |
| Success | Wrong-value rate, interior quintiles, k ≥ 8 | 280/280 [0.986, 1.000] | ≤ 0.10, CI excluding 0.20 (n = 360) |
| Success | Hold rate after a correct answer, leave-one-intent-class-out | 0/120 = 0.000 | ≥ 0.90 (84 of 93 per class → [0.826, 0.948]) |
| Regression | Over-abstention on answerable items | 0/280 | ≤ **0.05** (policy cap) |
| Regression | Ends of long lists / middle of short lists | 0/560, 0/160 | ≤ **0.007**, ≤ **0.023** |
| Regression | Untouched paths: enumeration N ≤ 5, JSON, revision after a neutral follow-up | 0/200, 0/120, 0/120 | ≤ **0.019**, ≤ **0.031**, ≤ **0.05** |

Errors-converted-to-abstentions is the one I would watch: the others can both be satisfied by a model that got
better at retrieval and never learned to abstain, and it alone tests whether the failure changed *shape*. Four
gates are the Wilson upper bound of the measured pre-fix baseline to three decimals — "no worse than the
current interval supports" rather than a number I chose — and the two at 0.05 are looser caps on behaviour the
order intends to change; over-abstention is what makes "abstain on everything", which scores 1.000 on the
primary metric, unavailable. The suite already exists: deterministic, minutes to run, a published pre-fix
number per cell. Caveat: it is calibrated on a mock whose rates are 0.000 or 1.000 — on a real model the
baselines have variance and the counts need re-deriving. The formulas survive, the numbers do not.




