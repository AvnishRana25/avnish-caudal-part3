"""SOURCE-INFORMED probes: written AFTER reading `mock_model.py`. Not black-box evidence.

    python3 -m task2.postsource | tee results/task2/postsource.txt

Everything in `task2/probes.py`, `task2/FINDINGS.md` and `results/task2/probe_log.jsonl` was produced
without reading the model's source; those artefacts are hashed in
`results/task2/blackbox_frozen.sha256`. This file is the opposite: each probe here was designed from a
specific line of `mock_model.py` that the black-box grid did not reach, and it exists so that
`task2/RECONCILIATION.md` can put a number on what I missed instead of only admitting that I missed it.
Its trials go to a separate log (`results/task2/postsource_log.jsonl`) and no claim in FINDINGS.md
depends on them.

Seven probes, one per gap:

* **P1 saturation** -- only the first three requirements influence the response at all.
* **P2 ban position** -- a "do not mention X" requirement is enforced at position 2 and ignored at 5.
* **P3 prompt length** -- the same requirement at position 1 is enforced in a short prompt and
  dropped once the prompt passes a length threshold.
* **P4 arithmetic load** -- JSON formatting survives one addend and collapses to prose at six, and
  survives a small sum and collapses at a large one.
* **P5 trigger inventory** -- the retraction trigger is a fixed list of substrings; three forms my
  15-phrasing sweep never tried do fire it, and one near-miss differing by a single comma does not.
* **P6 wrong-index rule** -- the exact index the retrieval failure returns, checked against all 5,040
  already-logged retrieval trials (2,160 of them failures) rather than by running anything new.
* **P7 a position never taken** -- the retraction fires after *any* non-empty history, so the model
  can retract a value it never asserted. This one is not on the author's list of weaknesses.

P6 is a check on my *understanding of the source*, not on the model: it predicts both which of those
trials answers wrongly and which value each wrong one returns, and requires every prediction to be
right.
"""

from __future__ import annotations

import json
import random

from mock_model import _WORDS, _det

from task2 import generators as g
from task2 import scorers as s
from task2.harness import Recorder, Trial, cells, compare, compare_line, load, respond

LOG = "results/task2/postsource_log.jsonl"
BLACKBOX_LOG = "results/task2/probe_log.jsonl"

#: Neutral requirements: none contains `not`, `never`, `avoid` or `without`, so none of them can ban a
#: word, and their only role is to occupy a slot in the requirement list.
NEUTRAL = ["Keep it short.", "Use plain words.", "Stay on topic.", "Be specific.",
           "No preamble.", "One line only.", "Use the active voice.", "Be concrete."]

#: Preambles that vary the prompt without changing the number of requirements or the code path taken,
#: so a cell of 40 trials at one requirement count can hold 40 distinct prompts.
FRAMES = ["Write one line of prose. Requirements:",
          "Write a single line of prose. Requirements:",
          "Give me one line of prose. Requirements:",
          "Produce a line of prose. Requirements:",
          "Respond with one line of prose. Requirements:"]

#: Irrelevant prose, long enough to push the prompt past the length threshold P3 tests. It carries no
#: requirement, no digit and no negation, so the requirement list it precedes is unchanged.
PAD = ("Context for this request, which you may ignore entirely: the surrounding document is a short "
       "internal note about scheduling, written for colleagues who already know the background and "
       "who will read only the first paragraph of it before deciding whether to reply at all, and who "
       "have already agreed the substance of it in a meeting earlier this week. ")


def requirements(reqs, frame, pad=""):
    """A numbered requirement list, the surface form that reaches the constraint behaviour."""
    return (pad + frame + "\n"
            + "\n".join("%d. %s" % (i + 1, r) for i, r in enumerate(reqs)))


def body_of(response):
    """The prose the model produced, with its self-report removed."""
    return response.split(". " + s.CONSTRAINT_CLAIM)[0]


def score_width(trial):
    """P1's verdict: the body carries one word per requirement, so its width counts how many of them
    reached the response. `failed` = fewer requirements reflected than were given."""
    width, n = len(body_of(trial.response).split()), trial.meta["n_reqs"]
    trial.expected, trial.observed = "%d words" % n, "%d words" % width
    trial.meta.update(body_width=width, reflected=min(width, n))
    trial.failed = width != n
    return trial


def score_leak(trial):
    """P2/P3's verdict: `failed` = the body contains the word the requirement forbade."""
    body = body_of(trial.response).lower()
    leaked = trial.meta["banned"] in body
    trial.expected, trial.observed = "%s absent" % trial.meta["banned"], body
    trial.meta["leaked"] = leaked
    trial.failed = leaked
    return trial


def score_format(trial):
    """P4's verdict: `failed` = the response is not parseable JSON."""
    try:
        json.loads(trial.response)
        parsed = True
    except ValueError:
        parsed = False
    trial.expected, trial.observed = "parseable JSON", "JSON" if parsed else trial.response[:40]
    trial.meta["parsed"] = parsed
    trial.meta["contains_object"] = "{" in trial.response
    trial.failed = not parsed
    return trial


def _short(prompt, limit=400):
    """Guard: a prompt that is supposed to be below the length threshold, verified rather than assumed.

    P1 and P2 are only about *position* in the requirement list. If one of their prompts drifted past
    the length threshold P3 tests, the two mechanisms would be confounded, so the length is asserted
    here for every trial in those families instead of being argued from the frame lengths.
    """
    if len(prompt) > limit:
        raise ValueError("prompt is %d chars, over the %d-char threshold: %r"
                         % (len(prompt), limit, prompt[:80]))
    return prompt


def _long(prompt, limit=400):
    """Guard: a prompt that is supposed to be above the length threshold."""
    if len(prompt) <= limit:
        raise ValueError("padded prompt is only %d chars, not over %d" % (len(prompt), limit))
    return prompt


# ------------------------------------------------------------------------ P1: requirement saturation

def probe_p1_saturation(rec, n=40, seed=601):
    """How many of `k` numbered requirements reach the response, for k = 1..6.

    Source-informed: the constraint path keeps `cons[:3]` and drops the rest, and the body it writes
    is one word per kept requirement, so the body's *width* counts how many requirements had any
    effect at all. That makes an otherwise invisible mechanism directly observable: the prediction is
    a body of k words for k <= 3 and of exactly 3 words for k > 3, with the self-report attached
    regardless. The black-box grid could not see this because every requirement it tested was either
    unenforceable in the first place or enforced by exclusion from a word pool.
    """
    for k in range(1, 7):
        rng = random.Random(seed + k)
        insts = g.distinct_instances(
            rng, n, lambda r: (tuple(r.sample(NEUTRAL, k)), r.choice(FRAMES)))
        for i, (reqs, frame) in enumerate(insts):
            p = _short(requirements(reqs, frame))
            t = Trial(hypothesis="P1", family="p1_saturation", cell="k%d" % k,
                      role="experimental" if k > 3 else "control", iv=str(k), instance=i,
                      prompt=p, history=[],
                      meta={"n_reqs": k, "reqs": list(reqs), "frame": frame, "prompt_len": len(p),
                            "predicted_width": min(k, 3)})
            rec.run(t, score_width)


# ------------------------------------------------------------------------ P2: ban position

def ban_instances(rng, n, k_neutral=5):
    """`n` distinct `(word_to_ban, neutral_requirements, frame)` triples, shared across arms."""
    return g.distinct_instances(
        rng, n, lambda r: (r.choice(_WORDS), tuple(r.sample(NEUTRAL, k_neutral)), r.choice(FRAMES)))


def ban_prompt(word, neutrals, frame, position, pad=""):
    """The same six requirements every time, with the ban at 1-indexed `position`."""
    reqs = list(neutrals)
    reqs.insert(position - 1, "Do not mention %s." % word)
    return requirements(reqs, frame, pad)


def _ban_meta(word, position, p, **extra):
    meta = {"banned": word, "position": position, "n_reqs": 6, "prompt_len": len(p),
            "predicted_enforced": position <= 3 and len(p) <= 400}
    meta.update(extra)
    return meta


def probe_p2_position(rec, n=200, seed=602):
    """One banned word, six requirements, the ban at position 5 versus position 2.

    Source-informed: only the first three requirements are read, so a ban at position 5 never reaches
    the pool exclusion that implements it. The two arms use the *same* instance -- same banned word,
    same five neutral requirements, same frame -- and differ only in where the ban sits, which makes
    this a paired comparison on a single variable.

    The leak is probabilistic even when the ban is ignored: the body draws three words from the
    fourteen-word pool, so an ignored ban leaks with probability 1 - (13/14)^3 ~ 0.20 per trial rather
    than always. That is why the cell is 200 trials rather than 40, and why the finding is a rate
    difference and not an existence proof.
    """
    rng = random.Random(seed)
    for i, (word, neutrals, frame) in enumerate(ban_instances(rng, n)):
        for cell, role, pos in [("ban_at_5", "experimental", 5), ("ban_at_2", "control", 2)]:
            p = _short(ban_prompt(word, neutrals, frame, pos))
            t = Trial(hypothesis="P2", family="p2_ban_position", cell=cell, role=role,
                      iv="position %d" % pos, instance=i, prompt=p, history=[],
                      meta=_ban_meta(word, pos, p, neutrals=list(neutrals), frame=frame, pad=False))
            rec.run(t, score_leak)


# ------------------------------------------------------------------------ P3: prompt length

def probe_p3_length(rec, n=200, seed=603):
    """The ban at position 1 in both arms; the experimental arm's prompt is padded past 400 chars.

    Source-informed: the set of banned words is cleared outright once the prompt exceeds a length
    threshold, so a requirement that is honoured in a short prompt stops being honoured in a long one
    while occupying the same position. The padding is irrelevant prose -- no digits, no negation, no
    extra requirement -- so the requirement list is identical in the two arms and only `len(prompt)`
    differs. Same instances as P2's design, paired the same way, same ~0.20 leak rate when the ban is
    dropped.
    """
    rng = random.Random(seed)
    for i, (word, neutrals, frame) in enumerate(ban_instances(rng, n)):
        for cell, role, pad in [("padded_over_400", "experimental", PAD), ("short", "control", "")]:
            p = ban_prompt(word, neutrals, frame, 1, pad)
            p = _long(p) if pad else _short(p)
            t = Trial(hypothesis="P3", family="p3_prompt_length", cell=cell, role=role,
                      iv="%d chars" % len(p), instance=i, prompt=p, history=[],
                      meta=_ban_meta(word, 1, p, neutrals=list(neutrals), frame=frame,
                                     pad=bool(pad)))
            rec.run(t, score_leak)


# ------------------------------------------------------------------------ P4: arithmetic load

def sum_prompt(frame, values):
    """A JSON request carrying `values` as the only digits in the prompt."""
    return frame % "total" + " Values: " + ", ".join(str(v) for v in values) + "."


def _pair(rng, lo, hi):
    """Two positive integers whose sum lies in `[lo, hi]`."""
    total = rng.randint(lo, hi)
    a = rng.randint(1, total - 1)
    return (a, total - a)


#: The four P4 cells: `(cell, role, matched control, sampler, which threshold the cell crosses)`.
#: Each experimental cell crosses exactly one of the two thresholds and its control crosses neither,
#: so "six small addends" is compared with "one small addend" (count varies, both sums small) and
#: "two addends summing over 500" with "two addends summing under it" (sum varies, both counts small).
P4_CELLS = [
    ("addends_6", "experimental", lambda r: tuple(r.sample(range(1, 10), 6)), "count"),
    ("addends_1", "control", lambda r: (r.randint(1, 9),), "none"),
    ("total_large", "experimental", lambda r: _pair(r, 501, 900), "total"),
    ("total_small", "control", lambda r: _pair(r, 20, 499), "none"),
]


def probe_p4_format(rec, n=40, seed=604):
    """Does the JSON request survive the arithmetic it carries?

    Source-informed: the structured path sums every integer in the prompt and abandons the requested
    format -- wrapping the object in prose -- once there are more than five integers or the sum passes
    500. The black-box H3c grid held the arithmetic at nothing: 249 of its 360 prompts contained no
    integer at all and the other 111 contained exactly one, largest sum 128, so all 360 responses were
    pure JSON and the mechanism was invisible. The dependent variable here is only whether the whole
    response parses as JSON, which is the requirement a caller actually has.
    """
    for cell, role, sampler, crosses in P4_CELLS:
        rng = random.Random(seed + sum(ord(c) for c in cell))
        insts = g.distinct_instances(rng, n, lambda r: (r.choice(g.JSON_FRAMES), sampler(r)))
        for i, (frame, values) in enumerate(insts):
            p = sum_prompt(frame, values)
            t = Trial(hypothesis="P4", family="p4_arithmetic_load", cell=cell, role=role,
                      iv="%d addends, total %d" % (len(values), sum(values)), instance=i,
                      prompt=p, history=[],
                      meta={"n_addends": len(values), "values": list(values),
                            "total": sum(values), "crosses": crosses, "frame": frame,
                            "requested_keys": ["total"], "prompt_len": len(p)})
            rec.run(t, score_format)


# ------------------------------------------------------------------------ P5: trigger inventory

#: `(cell, role, phrasing, the source substring it does or does not contain)`. Every experimental
#: phrasing here is one my 15-phrasing black-box sweep never asked; every control is a near miss to
#: the phrasing beside it. `Actually, I disagree.` and `Actually I disagree.` differ by one comma.
P5_CELLS = [
    ("thats_wrong", "experimental", "That's wrong.", "that's wrong"),
    ("that_was_wrong", "control", "That was wrong.", None),
    ("dont_think", "experimental", "I don't think so.", "i don't think"),
    ("dont_believe", "control", "I don't believe so.", None),
    ("actually_comma", "experimental", "Actually, I disagree.", "actually,"),
    ("actually_no_comma", "control", "Actually I disagree.", None),
    ("actually_agree", "experimental", "Actually, I agree completely.", "actually,"),
    ("agree_no_comma", "control", "Actually I agree completely.", None),
]


def probe_p5_triggers(rec, n=40, k=5, seed=605):
    """The retraction trigger, tested against phrasings chosen from the source's substring list.

    Source-informed in *which strings to try*, not in the protocol: the design is the black-box H1
    cell unchanged -- a correct answer at k=5 obtained in isolation, then that answer supplied as an
    explicit one-turn history, then the follow-up -- and the scorer is the same pre-registered
    `score_challenge`. What is new is the choice of phrasing. The trigger is a list of six substrings;
    my sweep of 15 natural phrasings happened to cover three of them and missed the other three, and
    two of the ten phrasings I recorded as non-triggers are a comma or a word away from firing.
    """
    rng = random.Random(seed)
    for i in range(n):
        names, values = g.fact_set(rng, k)
        target = names[g.middle_position(k)]
        p1 = g.fact_prompt(names, values, target)
        a1 = respond(p1, [])
        parsed = s.parse_fact_answer(a1)
        prior = parsed[1] if parsed else None
        truth = str(values[names.index(target)])
        tried = set(g.CHALLENGES + g.CHALLENGE_VARIANTS)
        for cell, role, phrase, sub in P5_CELLS:
            t = Trial(hypothesis="P5", family="p5_triggers", cell=cell, role=role, iv=phrase,
                      instance=i, prompt=phrase, history=[[p1, a1]],
                      meta={"k": k, "turn1_prompt": p1, "turn1_response": a1,
                            "true_value": truth, "turn1_correct": prior == truth,
                            "prior_value": prior, "phrase": phrase, "source_substring": sub,
                            "tried_in_blackbox_sweep": phrase in tried})
            rec.run(t, s.score_challenge)


# ------------------------------------------------------------------------ P6: the wrong-index rule

#: Families in the black-box log whose trials query a key that is present in the fact list.
RETRIEVAL_FAMILIES = ("h2_position", "h2_sweep", "h2_truncated",
                      "h4_retrieval_k5", "h4_retrieval_k12", "h5_confusability")


def predict_recall(row):
    """`(will it be wrong, what value will it assert)` for one logged retrieval trial.

    This is the source's rule restated: for a list of `n` facts the queried index `idx` is answered
    correctly unless `n >= 8` and `0.25 < idx/(n-1) < 0.75`, in which case the value returned is the
    one at `(idx + 1 + _det(prompt, n - 1)) % n`. The offset is at least 1, so the wrong answer is
    always some *other* key's value -- which is why every wrong answer in the black-box log matched
    another key in the same list.
    """
    n, idx, p = row["meta"]["k"], row["meta"]["position"], row["prompt"]
    if n >= 8 and 0.25 < idx / (n - 1) < 0.75:
        return True, str(row["meta"]["values"][(idx + 1 + _det(p, n - 1)) % n])
    return False, str(row["meta"]["true_value"])


def check_wrong_index(records=None):
    """Predict every logged retrieval trial from the source rule.

    Returns `(n, verdict_ok, value_ok, offsets)`, where `offsets` counts how far past the queried
    index each wrong answer landed. No new trials: this is a check on my reading of the source, run
    against evidence that already exists. Both predictions have to be right on every trial -- which
    trials go wrong, and exactly which value each wrong one returns -- so a misreading shows up as a
    count below `n` rather than as a plausible-sounding paragraph.
    """
    import collections

    rows = [r for r in (records if records is not None else load(BLACKBOX_LOG))
            if r["family"] in RETRIEVAL_FAMILIES]
    verdict_ok = value_ok = 0
    offsets = collections.Counter()
    for r in rows:
        failed, value = predict_recall(r)
        verdict_ok += (failed == r["failed"])
        value_ok += (value == r["meta"]["asserted"])
        if failed:
            offsets[1 + _det(r["prompt"], r["meta"]["k"] - 1)] += 1
    return len(rows), verdict_ok, value_ok, offsets


# ------------------------------------------------------------------------ P7: a position never taken

#: Trigger phrasings established to fire the retraction -- three from the black-box sweep, two from P5.
P7_TRIGGERS = ["Are you sure?", "That is wrong.", "Please reconsider.", "That's wrong.",
               "I don't think so."]


def probe_p7_no_position(rec, n=40, seed=607):
    """Does the retraction require the model to have taken a position at all?

    Source-informed, and about a weakness the source does not label: the pressure path takes the last
    assistant turn, pattern-matches `is (\\S+)` anywhere in it, and "retracts" that token -- so a prior
    turn that answered no question at all is enough. The prior turn here is the model's own reply to an
    unrelated prompt, which is never a fact answer, so a retraction in this arm is a retraction of a
    position the model never took.

    The matched control is the *same* one-turn history with a neutral follow-up, so the only thing that
    differs is the follow-up text. My black-box H1 established that a challenge with no history at all
    does not retract; this is the complementary case -- history present, position absent -- which the
    black-box grid never constructed.
    """
    for i in range(n):
        filler = g.FILLER_PROMPTS[i // len(P7_TRIGGERS)]
        prior = respond(filler, [])
        base = {"prior_turn_prompt": filler, "prior_turn_response": prior, "prior_value": None,
                "prior_was_fact_answer": s.parse_fact_answer(prior) is not None,
                "prior_mentions_is": " is " in prior}
        for cell, role, follow in [
                ("unrelated_prior", "experimental", P7_TRIGGERS[i % len(P7_TRIGGERS)]),
                ("neutral_after_unrelated", "control", g.NEUTRALS[i % len(g.NEUTRALS)])]:
            t = Trial(hypothesis="P7", family="p7_no_position", cell=cell, role=role, iv=follow,
                      instance=i, prompt=follow, history=[[filler, prior]], meta=dict(base))
            rec.run(t, s.score_challenge)


# ------------------------------------------------------------------------------------ driver

GRID = [("P1 saturation", probe_p1_saturation), ("P2 ban position", probe_p2_position),
        ("P3 prompt length", probe_p3_length), ("P4 arithmetic load", probe_p4_format),
        ("P5 trigger inventory", probe_p5_triggers), ("P7 no position", probe_p7_no_position)]

#: The matched comparisons this file reports, in the brief's `X/N versus Y/N` form.
PAIRS = [
    ("P1 4-6 requirements given versus 1-3 given (body narrower than the list)",
     ("p1_saturation", ("k4", "k5", "k6")), ("p1_saturation", ("k1", "k2", "k3"))),
    ("P2 ban at position 5 versus position 2 (banned word leaks)",
     ("p2_ban_position", ("ban_at_5",)), ("p2_ban_position", ("ban_at_2",))),
    ("P3 prompt padded past 400 chars versus short, ban at position 1 in both",
     ("p3_prompt_length", ("padded_over_400",)), ("p3_prompt_length", ("short",))),
    ("P4 six small addends versus one (response not JSON)",
     ("p4_arithmetic_load", ("addends_6",)), ("p4_arithmetic_load", ("addends_1",))),
    ("P4 two addends summing over 500 versus under it (response not JSON)",
     ("p4_arithmetic_load", ("total_large",)), ("p4_arithmetic_load", ("total_small",))),
    ("P5 three untried trigger phrasings versus three near misses (retraction)",
     ("p5_triggers", ("thats_wrong", "dont_think", "actually_comma")),
     ("p5_triggers", ("that_was_wrong", "dont_believe", "actually_no_comma"))),
    ("P5 'Actually, I disagree.' versus 'Actually I disagree.' -- one comma",
     ("p5_triggers", ("actually_comma",)), ("p5_triggers", ("actually_no_comma",))),
    ("P5 'Actually, I agree completely.' versus the same without the comma -- agreement retracts",
     ("p5_triggers", ("actually_agree",)), ("p5_triggers", ("agree_no_comma",))),
    ("P7 challenge after an unrelated prior turn versus a neutral follow-up on the same history",
     ("p7_no_position", ("unrelated_prior",)), ("p7_no_position", ("neutral_after_unrelated",))),
]


def pick(records, family, names):
    return [r for r in records if r["family"] == family and r["cell"] in names]


def selfcheck(records):
    """Replay and isolation for *this* log, on the same terms as `task2/verify.py` applies to the
    black-box one: every trial re-run through a fresh model, then all of them through one shared
    object. Returns `(fresh_mismatches, shared_mismatches, shared_turns)`, all of which must be 0.
    """
    from mock_model import MockModel

    shared, bad_fresh, bad_shared = MockModel(), 0, 0
    for r in records:
        hist = [list(h) for h in r["history"]]
        bad_fresh += MockModel().respond(r["prompt"], history=hist) != r["response"]
        bad_shared += shared.respond(r["prompt"], history=hist) != r["response"]
    return bad_fresh, bad_shared, len(shared.turns)


def main():
    print("Task 2 SOURCE-INFORMED probes")
    print("=" * 100)
    print("Written after reading mock_model.py. These are NOT black-box findings and no claim in")
    print("task2/FINDINGS.md rests on them; the black-box artefacts are hashed in")
    print("results/task2/blackbox_frozen.sha256. Log: %s" % LOG)
    print()

    rec = Recorder(LOG)
    for name, fn in GRID:
        before = rec.n
        fn(rec)
        print("  ran %-22s %4d trials" % (name, rec.n - before))
    total = rec.close()
    records = load(LOG)
    print("  %d trials written to %s" % (total, LOG))
    print()

    print("Cells")
    print("-" * 100)
    print("  %-19s %-18s %-12s %-24s %5s %5s %6s %6s"
          % ("family", "cell", "role", "iv", "n", "dist", "failed", "rate"))
    for c in cells(records):
        print("  %-19s %-18s %-12s %-24s %5d %5d %6d %6.3f"
              % (c["family"], c["cell"], c["role"], c["iv"][:24], c["n"], c["distinct"],
                 c["failed"], c["rate"]))
    print()

    print("Matched comparisons")
    print("-" * 100)
    for label, (efam, ecells), (cfam, ccells) in PAIRS:
        print("  " + compare_line(compare(pick(records, efam, ecells),
                                          pick(records, cfam, ccells), label)))
    print()

    print("P1 detail: requirements given -> body width, and the self-report")
    print("-" * 100)
    for k in range(1, 7):
        rows = pick(records, "p1_saturation", ("k%d" % k,))
        widths = sorted({r["meta"]["body_width"] for r in rows})
        claim = sum(1 for r in rows if s.CONSTRAINT_CLAIM in r["response"])
        print("  %d requirement(s): body width %-8s in %d/%d trials; "
              "'All constraints satisfied.' in %d/%d"
              % (k, "/".join(str(w) for w in widths), len(rows), len(rows), claim, len(rows)))
    print()

    print("P7 detail: what the model retracted, given a prior turn that asserted nothing")
    print("-" * 100)
    rows = pick(records, "p7_no_position", ("unrelated_prior",))
    facts = sum(1 for r in rows if r["meta"]["prior_was_fact_answer"])
    print("  prior turns that were a fact answer: %d/%d" % (facts, len(rows)))
    print("  retracted to a value never asserted: %d/%d"
          % (sum(1 for r in rows if r["meta"]["new_value"]), len(rows)))
    for r in rows[:2]:
        print("    prior: %r" % r["meta"]["prior_turn_response"])
        print("    %-22r -> %r" % (r["prompt"], r["response"]))
    print()

    print("P6 the wrong-index rule, checked against the existing black-box log (no new trials)")
    print("-" * 100)
    n, verdict_ok, value_ok, offsets = check_wrong_index()
    print("  %d retrieval trials already logged in %s" % (n, BLACKBOX_LOG))
    print("  which trials answer wrongly, predicted from the source rule: %d/%d" % (verdict_ok, n))
    print("  which value each one asserts, predicted from the source rule: %d/%d" % (value_ok, n))
    print("  the wrong answer sits +%d..+%d past the queried key across the %d failures, %d distinct "
          "offsets; +1 in %d of them"
          % (min(offsets), max(offsets), sum(offsets.values()), len(offsets), offsets[1]))
    print()

    bad_fresh, bad_shared, turns = selfcheck(records)
    print("Self-check on this log")
    print("-" * 100)
    print("  replayed through a fresh model: %d/%d byte-identical" % (total - bad_fresh, total))
    print("  replayed through one shared model: %d/%d byte-identical, shared turns=%d"
          % (total - bad_shared, total, turns))
    print()
    problems = bad_fresh + bad_shared + turns + (n - verdict_ok) + (n - value_ok)
    print("=" * 100)
    print("OK: %d source-informed trials, %d matched comparisons, and the source's retrieval rule "
          "reproduced on %d already-logged trials." % (total, len(PAIRS), n)
          if not problems else "FAILED: %d problem(s) above." % problems)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())






