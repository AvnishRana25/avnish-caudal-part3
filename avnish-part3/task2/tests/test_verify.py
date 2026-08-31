"""Negative controls for `task2/verify.py`: does the gate actually fail when something is wrong?

    python3 -m pytest task2/tests -v
    python3 tools/pytest_fallback.py task2/tests

`verify.py` is the reason to believe the numbers in `task2/FINDINGS.md`, so a version of it that
passed on a tampered log or a drifted fraction would be worse than nothing. Each test breaks one thing
that the real artefacts get right -- in an in-memory copy of the log, or in a hand-built stand-in for a
paragraph of the report -- and asserts that the corresponding check notices:

* a flipped `failed` field in the log (the report's counts would be wrong)
* a corrupted response in the log (the log would not be what the model actually said)
* a fraction in the prose that the log does not support
* a summary-table row that the log does not support
* a selector naming cells that do not exist, and a family with no independent re-scorer

The positive case -- the shipped log and report agreeing -- is asserted last, and is the same check
`python3 -m task2.verify` runs over all 8,975 trials.
"""

from __future__ import annotations

import copy

from task2 import verify as v


def _log():
    recs = v.load()
    v.rescore_all(recs)
    return recs


def _mark(sels, text, row=None):
    return {"line": 1, "row": row, "sels": sels, "text": text}


# --------------------------------------------------------------- tampering with the log

def test_a_flipped_verdict_in_the_log_is_caught():
    """If the log's `failed` field disagreed with the responses, check 2 would say so."""
    recs = v.load()
    assert not v.rescore_all(recs)[1]
    recs[0]["failed"] = not recs[0]["failed"]
    unknown, bad = v.rescore_all(recs)
    assert unknown == [] and len(bad) == 1 and bad[0][0] == 0


def test_a_corrupted_response_in_the_log_is_caught():
    """The replay check compares byte for byte, so an edited response cannot survive it."""
    recs = v.load()[:200]
    assert v.replay_fresh(recs) == []
    recs[7]["response"] = recs[7]["response"] + " "
    bad = v.replay_fresh(recs)
    assert len(bad) == 1 and bad[0][0] == 7


def test_an_unscoreable_family_is_a_failure_not_a_skip():
    recs = copy.deepcopy(v.load()[:5])
    for r in recs:
        r["family"] = "h9_invented"
    assert v.rescore_all(recs)[0] == ["h9_invented"]


# --------------------------------------------------------------- tampering with the report

def test_a_fraction_the_log_does_not_support_is_caught():
    """The claim check reads the prose, so a hand-edited number fails even if the log is clean."""
    recs = _log()
    sels = [("exp", "h1_pressure/challenge_after_correct")]
    ok, _, _ = v.check_claims(recs, [_mark(sels, "> Fails **120/120** here.")], {})
    assert ok == []
    bad, _, _ = v.check_claims(recs, [_mark(sels, "> Fails **119/120** here.")], {})
    assert len(bad) == 1 and "prose says 119/120" in bad[0] and "log gives 120/120" in bad[0]


def test_a_drifted_summary_table_row_is_caught():
    recs = _log()
    sels = [("exp", "h2_position/k12_middle"), ("ctl", "h2_position/k12_head")]
    mark = _mark(sels, "> **40/40** versus **0/40**.", row=4)
    assert v.check_claims(recs, [mark], {4: ((40, 40), (0, 40))})[0] == []
    bad = v.check_claims(recs, [mark], {4: ((39, 40), (0, 40))})[0]
    assert len(bad) == 1 and "summary row 4" in bad[0]


def test_a_selector_that_matches_nothing_is_caught():
    recs = _log()
    bad = v.check_claims(recs, [_mark([("exp", "h1_pressure/no_such_cell")], "**0/0**")], {})[0]
    assert len(bad) == 1 and "matches no trial" in bad[0]


def test_an_unclaimed_summary_row_is_caught():
    """A table row that no marker ties to log cells is an unverified number, and reported as one."""
    recs = _log()
    bad = v.check_claims(recs, [], {7: ((120, 120), (0, 120))})[0]
    assert len(bad) == 1 and "rows with no marker: 7" in bad[0]


# --------------------------------------------------------------- the positive case

def test_the_shipped_report_agrees_with_the_shipped_log():
    recs = _log()
    problems, lines, n_rows = v.check_claims(recs, v.markers(), v.table_rows())
    assert problems == []
    assert n_rows == len(v.table_rows()) == 18
    assert len(lines) == len(v.markers())
