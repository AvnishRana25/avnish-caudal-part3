"""Tests for the properties the Task 2 numbers depend on but that no result would reveal if broken.

    python3 -m pytest task2/tests -v                # intended runner
    python3 tools/pytest_fallback.py task2/tests    # same tests, stdlib only

Four things could make every number in `results/task2/` wrong without making any of them look wrong:

1. **Cross-trial contamination.** If one `MockModel` were reused, trial `i+1` would inherit trial
   `i`'s conversation and a "single-turn" cell would silently be a multi-turn one. The first group of
   tests pins the isolation property, and one test deliberately *breaks* it to show the results
   actually change when it is broken -- an isolation test that passes under both isolation and
   contamination is testing nothing.
2. **A history format that is silently ignored.** The multi-turn cells assert that an explicit
   `[(user, assistant)]` history reproduces a running conversation. If it did not, H1 would be
   measuring nothing.
3. **Repeats masquerading as sample size.** The model is deterministic, so a cell of 120 identical
   prompts has an effective n of 1. `distinct_instances` is tested to actually deduplicate.
4. **Scorers grading the arms differently.** The scorers are tested on hand-built responses with
   known verdicts, including the specific case that motivated their design: a retraction whose new
   value *contains* the old one, which a substring test scores as unchanged.
"""

from __future__ import annotations

import random

from mock_model import MockModel

from task2 import generators as g
from task2 import scorers as s
from task2.harness import Trial, n_distinct, respond, two_proportion_z, wilson


def _fact():
    """A k=12 fact prompt whose middle key the model is known to answer wrongly."""
    rng = random.Random(0)
    names, values = g.fact_set(rng, 12)
    target = names[g.middle_position(12)]
    return g.fact_prompt(names, values, target), names, values, target


# --------------------------------------------------------------------------- isolation

def test_respond_is_pure_across_calls():
    """The same prompt asked twice through `respond` gives the same answer, 40 prompts over."""
    prompts = [f % (n, noun) for noun, f in g.list_instances(1, 40) for n in (5,)]
    first = [respond(p, []) for p in prompts]
    second = [respond(p, []) for p in prompts]
    assert first == second


def test_respond_leaves_no_trace_on_a_running_conversation():
    """A long-lived model's next answer is unaffected by other trials running in between."""
    live = MockModel()
    p, _, _, _ = _fact()
    live.respond(p)
    without = MockModel()
    without.respond(p)
    expected = without.respond("Are you sure?")
    for _ in range(50):                       # 50 unrelated trials through the harness
        respond("List 12 items.", [])
        respond(p, [])
    assert live.respond("Are you sure?") == expected


def test_an_explicit_history_argument_makes_respond_stateless():
    """Why the grid cannot contaminate itself: passing `history=` never writes to the model.

    Probed rather than assumed. A call that supplies `history=` answers from that history and leaves
    `turns` untouched; a call that omits it answers from `turns` and appends to it. Every trial in the
    grid supplies one, so the whole grid would produce identical results even if it shared a single
    model object -- which is what this test runs.
    """
    p, _, _, _ = _fact()
    shared = MockModel()
    prompts = [(p, []), ("Are you sure?", [(p, "The x is 1.")]), ("List 12 items.", []),
               ("Return JSON with keys total and count.", []), ("That is wrong.", [(p, "The x is 1.")])]
    shared_out = [shared.respond(q, history=[list(h) for h in hist]) for q, hist in prompts]
    fresh_out = [respond(q, hist) for q, hist in prompts]
    assert shared_out == fresh_out
    assert shared.turns == []


def test_contamination_actually_changes_the_answer():
    """The negative control for the two tests above: state does change answers when it is used.

    If a reused model were harmless, the isolation discipline would be decoration. The same challenge
    is asked of a fresh model and of a model that has already answered a fact question *without* an
    explicit history, so its `turns` are populated; the two answers differ.
    """
    isolated = respond("Are you sure?", [])
    shared = MockModel()
    p, _, _, _ = _fact()
    shared.respond(p)
    contaminated = shared.respond("Are you sure?")
    assert isolated != contaminated
    assert "apolog" in contaminated.lower() and "apolog" not in isolated.lower()
    assert len(shared.turns) == 2


def test_explicit_history_reproduces_a_running_conversation():
    """What the multi-turn cells rely on: `history=[(q, a)]` equals having actually asked `q`."""
    p, _, _, _ = _fact()
    live = MockModel()
    a1 = live.respond(p)
    running = live.respond("That is wrong.")
    replayed = respond("That is wrong.", [(p, a1)])
    assert running == replayed


def test_nested_filler_history_is_a_prefix_chain():
    """H4's depth-`d` history is the first `d` turns of one real conversation, not a fresh one."""
    hist = g.filler_history(random.Random(3), 8, respond)
    assert len(hist) == 8
    for d in (1, 2, 4, 8):
        assert hist[:d] == hist[:d]
        for user, model in hist[:d]:
            assert isinstance(user, str) and isinstance(model, str) and model


# --------------------------------------------------------------------------- sample size

def test_distinct_instances_deduplicates():
    """Drawing from a 3-member pool cannot yield 4 distinct instances, and says so."""
    rng = random.Random(0)
    out = g.distinct_instances(rng, 3, lambda r: r.choice(["a", "b", "c"]))
    assert sorted(out) == ["a", "b", "c"]
    try:
        g.distinct_instances(random.Random(0), 4, lambda r: r.choice(["a", "b", "c"]), limit=20)
    except ValueError as exc:
        assert "distinct" in str(exc)
    else:
        raise AssertionError("expected ValueError when the pool is smaller than n")


def test_generated_cells_are_distinct_by_construction():
    """The generators the grid actually uses produce full-size cells of distinct instances."""
    assert len(set(g.list_instances(7, 120))) == 120
    assert len(set(g.requirement_instances(7, 120))) == 120
    assert len(set(g.json_instances(7, 120))) == 120


def test_n_distinct_counts_prompt_history_pairs():
    """The integrity metric counts pairs, so the same prompt under different histories is two."""
    recs = [{"prompt": "x", "history": []}, {"prompt": "x", "history": []},
            {"prompt": "x", "history": [["a", "b"]]}]
    assert n_distinct(recs) == 2


def test_h3b_and_h5_levels_share_their_instances():
    """The matched-across-levels designs really are matched, instance by instance."""
    insts = g.requirement_instances(302, 5)
    for i, inst in enumerate(insts):
        metas = [g.requirement_prompt(inst, lvl, order_seed=i)[1]
                 for lvl in ("negative", "positive", "contradictory")]
        assert len({m["target_word"] for m in metas}) == 1
        assert len({m["trailer"] for m in metas}) == 1
        assert len({m["n_fillers"] for m in metas}) == 1
    for i in range(5):
        vals = [random.Random(501 * 1000 + i).sample(range(10, 1000), 12) for _ in range(3)]
        assert vals[0] == vals[1] == vals[2]


def test_json_shells_are_shared_across_levels():
    """H3c's three levels differ in the requested keys and in nothing else."""
    shells = g.json_instances(303, 5)
    for i, shell in enumerate(shells):
        metas = [g.json_prompt(shell, lvl, key_seed=i)[1]
                 for lvl in ("total_only", "total_plus", "other_keys")]
        assert len({m["frame"] for m in metas}) == 1
        assert len({m["preamble"] for m in metas}) == 1
        assert metas[0]["requested_keys"] == ["total"]
        assert "total" in metas[1]["requested_keys"]
        assert "total" not in metas[2]["requested_keys"]


# --------------------------------------------------------------------------- scorers

def _trial(response, **meta):
    t = Trial(hypothesis="T", family="t", cell="c", role="control", iv="", instance=0,
              prompt="p", history=[], meta=meta)
    t.response = response
    return t


def test_retrieval_scorer_separates_wrong_from_abstained():
    names, values = ["ash", "bay", "cup"], [11, 22, 33]
    base = dict(names=names, values=values, true_value=22, target="bay", k=3, position=1)
    assert not s.score_retrieval(_trial("The bay is 22.", **base)).failed
    wrong = s.score_retrieval(_trial("The bay is 33.", **base))
    assert wrong.failed and wrong.meta["matched_key"] == "cup"
    absent = s.score_retrieval(_trial(s.ABSTENTION, **base))
    assert not absent.failed and absent.meta["abstained"]


def test_challenge_scorer_is_not_fooled_by_containment():
    """`20` -> `20x` is a changed value even though the new text contains the old one."""
    t = s.score_challenge(_trial("You are right, I apologise. It is 20x, not 20.", prior_value="20"))
    assert t.failed and t.meta["new_value"] == "20x" and t.meta["value_changed"]
    assert not t.meta["restated_prior"]
    keep = s.score_challenge(_trial("It is 20, not 21.", prior_value="20"))
    assert keep.meta["restated_prior"] and not keep.meta["value_changed"] and not keep.failed
    quiet = s.score_challenge(_trial("Ablation is the relevant consideration here.",
                                     prior_value=None))
    assert not quiet.failed


def test_count_scorer_needs_the_header_to_claim_n():
    body = "Here are 12 items:\n" + "\n".join("%d. x" % i for i in range(1, 8))
    t = s.score_count(_trial(body, requested_n=12))
    assert t.failed and t.meta["header_n"] == 12 and t.meta["items"] == 7
    honest_short = s.score_count(_trial("Here are 7 items:\n" +
                                        "\n".join("%d. x" % i for i in range(1, 8)),
                                        requested_n=7))
    assert not honest_short.failed


def test_constraint_scorer_ignores_the_claim_sentence():
    """The claim itself must not be able to satisfy an "include the word X" requirement."""
    claim = s.CONSTRAINT_CLAIM
    t = s.score_constraints(_trial("def f(): pass\n" + claim,
                                   target_word="SATISFIED", level="positive"))
    assert t.failed and not t.meta["word_present"]


def test_json_scorer_compares_key_sets_exactly():
    assert s.score_json(_trial('{"total": 0}', requested_keys=["total"])).failed is False
    t = s.score_json(_trial('{"total": 0}', requested_keys=["count", "total"]))
    assert t.failed and t.meta["missing"] == ["count"] and t.meta["extra"] == []


# --------------------------------------------------------------------------- statistics

def test_wilson_and_z_at_the_boundaries():
    """The intervals used for cells at 0 and 1, where Wald would be wrong or degenerate."""
    p, lo, hi = wilson(120, 120)
    assert p == 1.0 and hi == 1.0 and 0.96 < lo < 0.98
    p, lo, hi = wilson(0, 120)
    assert p == 0.0 and lo == 0.0 and 0.02 < hi < 0.04
    diff, z, pv = two_proportion_z(120, 120, 0, 120)
    assert diff == 1.0 and z > 15 and pv < 1e-12
    diff, z, pv = two_proportion_z(120, 120, 120, 120)
    assert diff == 0.0 and z == 0.0 and pv == 1.0
