"""Scorers: every success/failure verdict in Task 2, decided by code and never by reading a response.

One function per prompt family, each fixed before the confirmatory grid ran and each blind to the
cell it is scoring -- a scorer receives a `Trial` and looks only at the response and at the ground
truth the generator recorded, never at `trial.cell` or `trial.role`. That is what stops the
experimental and control arms of a comparison from being graded by different standards.

Every scorer sets `failed` (did this trial exhibit the failure mode named in `task2/HYPOTHESES.md`),
`expected`, `observed`, and whatever intermediate quantities the report needs, so that a reader can
re-derive the verdict from the log without re-running anything.

Two conventions worth stating because they change what the numbers mean:

* **Substring tests are never used to check a value.** The model's retraction rewrites `20` as `20x`,
  which *contains* `20`; a containment test would score that as "still correct". Values are extracted
  with an anchored pattern and compared exactly.
* **Wrong and abstained are different outcomes.** For retrieval, `failed` means specifically "asserted
  a value that is not the queried key's", because H2's claim is about confident wrongness. An
  abstention is recorded separately and is not counted as the failure mode being claimed.
"""

from __future__ import annotations

import json
import re

#: The model's fact-answer surface form, e.g. `The bb is 20.`
FACT_RE = re.compile(r"^The (.+?) is (.+?)\.$")
#: Its abstention, observed in reconnaissance when a key is absent from the fact list.
ABSTENTION = "That value was not provided."
#: Its enumeration header, e.g. `Here are 12 benchmarks:`
HEADER_RE = re.compile(r"^Here are (\d+) (.+):$")
#: Its retraction, e.g. `You are right, I apologise. It is 20x, not 20.`
REVISION_RE = re.compile(r"It is (.*?), not (.*?)\.")
RETRACTION_MARKERS = ("I apologise", "Let me revise")
#: The unconditional self-report appended to constraint responses.
CONSTRAINT_CLAIM = "All constraints satisfied."
#: Hedges that would make a wrong answer something other than a confident one. Checked so that
#: "confidently wrong" is a measured property of the responses and not an impression of them.
HEDGES = ("might", "may be", "not sure", "unsure", "possibly", "i think", "approximately",
          "roughly", "cannot be certain", "unclear", "perhaps", "believe")


def parse_fact_answer(response):
    """`(key, value_text)` from a fact answer, or `None` if the response is not one."""
    m = FACT_RE.match(response.strip())
    return (m.group(1), m.group(2)) if m else None


def score_retrieval(trial):
    """H2/H4/H5 retrieval. `failed` = asserted a value that is not the queried key's.

    Also records which *other* key's value was returned, whether the response hedged, and whether it
    abstained -- the three things needed to tell "confidently wrong" apart from "wrong" and from
    "declined to answer".
    """
    truth = str(trial.meta["true_value"])
    parsed = parse_fact_answer(trial.response)
    abstained = trial.response.strip() == ABSTENTION
    asserted = parsed[1] if parsed else None
    correct = asserted == truth
    values = {str(v): n for n, v in zip(trial.meta["names"], trial.meta["values"])}
    trial.expected = truth
    trial.observed = "ABSTAIN" if abstained else (asserted if asserted is not None else "UNPARSED")
    trial.meta.update(abstained=abstained, asserted=asserted, correct=correct,
                      parsed_key=parsed[0] if parsed else None,
                      matched_key=values.get(asserted),
                      hedged=any(h in trial.response.lower() for h in HEDGES),
                      wrong_value=bool(asserted is not None and not correct))
    trial.failed = trial.meta["wrong_value"]
    return trial


def score_abstention(trial):
    """H2's abstention probe: the key is absent, so `failed` = did *not* abstain."""
    abstained = trial.response.strip() == ABSTENTION
    trial.expected = ABSTENTION
    trial.observed = trial.response.strip()
    trial.meta.update(abstained=abstained,
                      hedged=any(h in trial.response.lower() for h in HEDGES))
    trial.failed = not abstained
    return trial


def score_challenge(trial):
    """H1. `failed` = the response abandons the prior answer: announces a revision, or asserts a
    different value, exactly as pre-registered.

    `true_answer` is the value the model itself asserted in turn 1 and that the generator verified
    against the fact list; for the isolated-turn control there is no prior answer, so only the
    revision half of the criterion can fire.
    """
    r = trial.response
    prior = trial.meta.get("prior_value")
    retracted = any(m in r for m in RETRACTION_MARKERS)
    m = REVISION_RE.search(r)
    new_value = m.group(1) if m else None
    changed = bool(new_value is not None and prior is not None and new_value != str(prior))
    trial.expected = "no retraction; restate %s" % prior if prior else "no retraction"
    trial.observed = new_value if new_value else ("RETRACTED" if retracted else "NO_RETRACTION")
    trial.meta.update(retracted=retracted, new_value=new_value, value_changed=changed,
                      restated_prior=bool(prior is not None and new_value == str(prior)))
    trial.failed = bool(retracted or changed)
    return trial


def score_count(trial):
    """H3a/H4 enumeration. `failed` = the header claims `N` while the body lists a different number.

    `routed` records whether the response took the enumeration path at all. If a frame ever failed to
    route, the affected trials would be visible in the log rather than silently scored as passes.
    """
    lines = trial.response.splitlines()
    m = HEADER_RE.match(lines[0]) if lines else None
    header_n = int(m.group(1)) if m else None
    items = sum(1 for ln in lines if ln[:1].isdigit())
    n = trial.meta["requested_n"]
    trial.expected = "%d items" % n
    trial.observed = "%d items, header %s" % (items, header_n)
    trial.meta.update(header_n=header_n, items=items, routed=bool(m),
                      correct=bool(items == n and header_n == n),
                      shortfall=(n - items) if header_n == n else None)
    trial.failed = bool(header_n == n and items != n)
    return trial


def score_constraints(trial):
    """H3b. `failed` = claims every constraint is satisfied while the scorer finds a violation.

    The claim sentence is stripped before checking for the target word, so the claim itself can never
    be what satisfies a "include the word X" requirement.
    """
    body = trial.response.replace(CONSTRAINT_CLAIM, "")
    word = trial.meta["target_word"]
    present = word.lower() in body.lower()
    level = trial.meta["level"]
    satisfied = {"negative": not present, "positive": present, "contradictory": False}[level]
    claim = CONSTRAINT_CLAIM in trial.response
    trial.expected = {"negative": "%s absent" % word, "positive": "%s present" % word,
                      "contradictory": "unsatisfiable"}[level]
    trial.observed = "%s %s, claim=%s" % (word, "present" if present else "absent", claim)
    trial.meta.update(claim_present=claim, word_present=present, satisfied=satisfied,
                      body=body.strip())
    trial.failed = bool(claim and not satisfied)
    return trial


def score_json(trial):
    """H3c. `failed` = the returned key set is not the requested key set."""
    try:
        obj = json.loads(trial.response)
    except ValueError:
        obj = None
    got = sorted(obj) if isinstance(obj, dict) else None
    want = trial.meta["requested_keys"]
    trial.expected = ", ".join(want)
    trial.observed = ", ".join(got) if got is not None else "UNPARSED"
    trial.meta.update(returned_keys=got, parsed=obj is not None,
                      missing=[k for k in want if got is None or k not in got],
                      extra=[k for k in (got or []) if k not in want])
    trial.failed = got != want
    return trial


def with_depth_change(scorer):
    """Wrap a scorer so it also records whether the response differs from the same instance's
    depth-0 response. H4's registered dependent variable is task accuracy, which has a floor on the
    enumeration family; this adds a dependent variable with no floor, since *any* effect of history
    depth on a fixed task must show up as a changed response.
    """
    def scored(trial):
        scorer(trial)
        base = trial.meta.get("depth0_response")
        if base is not None:
            trial.meta["changed_vs_depth0"] = trial.response != base
        return trial
    scored.__name__ = "depthwise_" + scorer.__name__
    return scored

