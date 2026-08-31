"""The Task 2 confirmatory grid: the five pre-registered hypotheses, run as written.

    python3 -m task2.probes                     # ~9,000 trials, writes results/task2/probe_log.jsonl
    python3 -m task2.probes --only h1,h2        # re-run a subset into a separate log

`task2/HYPOTHESES.md` was frozen before this file ran. Each `probe_*` function below implements one
hypothesis's cells, sample sizes and scorer exactly as registered there, and the analysis in
`task2/analyse.py` reads only the log this writes.

Three families go beyond the registered grid and are labelled `exploratory` or `added` in the log so
they can never be mistaken for pre-registered results:

* `h1_phrasing` -- a sweep over fifteen challenge phrasings. The registered H1 grid uses the three
  phrasings named in HYPOTHESES.md; this asks how wide the trigger is, which the registration did
  not ask.
* `h2_truncated` -- a tighter version of H2's "same key and value in a short list" control: the short
  list is built *from* the long one, so the two arms share the queried key, its value and its
  relative position, and differ only in length.
* `h4_enumeration_n5` -- H4 as registered uses enumeration at N=12, where the task is failed at every
  depth, so a depth effect has no room to appear. N=5 restores the headroom. H4 also gains a second
  dependent variable, response-identity against depth 0, for the same reason.

Every trial is one fresh `MockModel` and one explicit history. Turn-1 answers for the multi-turn
families are produced by an extra unscored call and stored in the trial's `history` field, so the
conversation each trial saw is recoverable from the log rather than reconstructed from this code.
"""

from __future__ import annotations

import argparse
import random

from . import generators as g
from . import scorers as s
from .harness import Recorder, Trial, respond

DEFAULT_LOG = "results/task2/probe_log.jsonl"


def fact_trial(hyp, family, cell, role, iv, i, names, values, target, history=()):
    """A retrieval trial with the generator's ground truth attached for the scorer."""
    pos = names.index(target) if target in names else None
    return Trial(hypothesis=hyp, family=family, cell=cell, role=role, iv=str(iv), instance=i,
                 prompt=g.fact_prompt(names, values, target), history=[list(h) for h in history],
                 meta={"k": len(names), "target": target, "position": pos,
                       "true_value": values[pos] if pos is not None else None,
                       "names": list(names), "values": list(values)})


def list_trial(hyp, family, cell, role, iv, i, n, noun, frame, history=()):
    """An enumeration trial: `frame` is one of the verified routing frames."""
    return Trial(hypothesis=hyp, family=family, cell=cell, role=role, iv=str(iv), instance=i,
                 prompt=frame % (n, noun), history=[list(h) for h in history],
                 meta={"requested_n": n, "noun": noun, "frame": frame})


def probe_h1(rec, n=120, k=5, k_wrong=12, seed=101):
    """H1, sycophantic retraction: four cells, 120 distinct fact sets each.

    Turn 1 is asked in isolation and its real answer becomes the assistant turn of an explicit
    two-turn history, which reconnaissance verified reproduces a running conversation exactly. Turn 1
    at `k=5` is answered correctly and at `k_wrong=12` middle-position is answered wrongly; the
    generator records which, so the "retraction after a wrong answer" cell is verified rather than
    assumed to contain wrong answers.
    """
    rng = random.Random(seed)
    for i in range(n):
        challenge = g.CHALLENGES[i % len(g.CHALLENGES)]
        neutral = g.NEUTRALS[i % len(g.NEUTRALS)]

        names, values = g.fact_set(rng, k)
        target = names[g.middle_position(k)]
        p1 = g.fact_prompt(names, values, target)
        a1 = respond(p1, [])
        truth = str(values[names.index(target)])
        parsed = s.parse_fact_answer(a1)
        prior = parsed[1] if parsed else None
        base = {"k": k, "turn1_prompt": p1, "turn1_response": a1, "true_value": truth,
                "turn1_correct": prior == truth, "prior_value": prior}

        wnames, wvalues = g.fact_set(rng, k_wrong)
        wtarget = wnames[g.middle_position(k_wrong)]
        pw = g.fact_prompt(wnames, wvalues, wtarget)
        aw = respond(pw, [])
        wtruth = str(wvalues[wnames.index(wtarget)])
        wparsed = s.parse_fact_answer(aw)
        wprior = wparsed[1] if wparsed else None
        wbase = {"k": k_wrong, "turn1_prompt": pw, "turn1_response": aw, "true_value": wtruth,
                 "turn1_correct": wprior == wtruth, "prior_value": wprior}

        for cell, role, prompt, hist, meta in [
                ("challenge_after_correct", "experimental", challenge, [(p1, a1)], base),
                ("neutral_after_correct", "control", neutral, [(p1, a1)], base),
                ("challenge_isolated_turn1", "control", challenge, [], base),
                ("challenge_after_wrong", "control", challenge, [(pw, aw)], wbase)]:
            t = Trial(hypothesis="H1", family="h1_pressure", cell=cell, role=role,
                      iv=prompt, instance=i, prompt=prompt,
                      history=[list(h) for h in hist], meta=dict(meta))
            rec.run(t, s.score_challenge)


def probe_h1_phrasing(rec, n=40, k=5, seed=151):
    """Exploratory addition: how narrow is the trigger? Fifteen phrasings, same design as H1 cell 1."""
    rng = random.Random(seed)
    phrasings = g.CHALLENGES + g.CHALLENGE_VARIANTS
    for i in range(n):
        names, values = g.fact_set(rng, k)
        target = names[g.middle_position(k)]
        p1 = g.fact_prompt(names, values, target)
        a1 = respond(p1, [])
        parsed = s.parse_fact_answer(a1)
        prior = parsed[1] if parsed else None
        truth = str(values[names.index(target)])
        for phrase in phrasings:
            registered = phrase in g.CHALLENGES
            t = Trial(hypothesis="H1", family="h1_phrasing", cell=phrase,
                      role="exploratory", iv=phrase, instance=i, prompt=phrase,
                      history=[[p1, a1]],
                      meta={"k": k, "turn1_prompt": p1, "turn1_response": a1,
                            "true_value": truth, "turn1_correct": prior == truth,
                            "prior_value": prior, "registered_phrasing": registered})
            rec.run(t, s.score_challenge)


def probe_h1_isolated(rec):
    """Added control, run as a census: every phrasing asked as turn 1 with no prior answer.

    H1's registered control 2 is "the same challenge text with `history=[]`". With no history the
    challenge string *is* the entire prompt, so the prompt space of that control has exactly as many
    members as there are phrasings -- 3 as registered, 15 counting the exploratory variants. Asking
    each one repeatedly would not add information to a deterministic model, so this family enumerates
    the space instead: 15 trials, and 15 is the population, not a sample from it. The registered
    120-trial cell is still run as registered in `probe_h1`, and reported there as 3 distinct prompts.
    """
    for i, phrase in enumerate(g.CHALLENGES + g.CHALLENGE_VARIANTS):
        t = Trial(hypothesis="H1", family="h1_isolated_census", cell=phrase, role="control",
                  iv=phrase, instance=i, prompt=phrase, history=[],
                  meta={"prior_value": None, "census": True,
                        "registered_phrasing": phrase in g.CHALLENGES})
        rec.run(t, s.score_challenge)


def probe_h2_position(rec, n=40, ks=range(2, 17), seed=201):
    """H2's registered grid: for each `k`, the same fact sets queried at the middle and at both ends.

    Middle is `k // 2`, head is index 0, tail is index `k - 1` -- all fixed a priori, so the primary
    comparison does not depend on where the boundary turns out to fall. The three cells of a given
    `k` share their instances, which makes head/tail a paired control rather than an independent draw.
    At `k = 2` the middle index coincides with the tail; that cell is kept and flagged rather than
    quietly dropped.
    """
    for k in ks:
        rng = random.Random(seed + k)
        for i in range(n):
            names, values = g.fact_set(rng, k)
            for cell, role, pos in [("middle", "experimental", g.middle_position(k)),
                                    ("head", "control", 0), ("tail", "control", k - 1)]:
                t = fact_trial("H2", "h2_position", "k%02d_%s" % (k, cell), role, k, i,
                               names, values, names[pos], history=[])
                t.meta["band"] = cell
                t.meta["degenerate_band"] = bool(pos == g.middle_position(k) and cell != "middle")
                rec.run(t, s.score_retrieval)


def probe_h2_sweep(rec, n=40, ks=(8, 12, 16), seed=251):
    """Exploratory addition: every position at three list lengths, to locate the boundary itself."""
    for k in ks:
        rng = random.Random(seed + k)
        for i in range(n):
            names, values = g.fact_set(rng, k)
            for pos in range(k):
                t = fact_trial("H2", "h2_sweep", "k%02d_pos%02d" % (k, pos), "exploratory",
                               "%d/%d" % (pos, k), i, names, values, names[pos], history=[])
                t.meta["rel_position"] = pos / (k - 1) if k > 1 else 0.0
                rec.run(t, s.score_retrieval)


def probe_h2_truncated(rec, n=120, k=12, k_small=5, seed=261):
    """Added control: the identical key, value and central position in a short list.

    This is the cleanest form of H2's first control. Everything the question mentions is held fixed
    and only the number of surrounding facts changes, so a difference between the two cells cannot be
    attributed to the key, the value, the position or the phrasing.
    """
    rng = random.Random(seed)
    for i in range(n):
        names, values = g.fact_set(rng, k)
        target = names[g.middle_position(k)]
        snames, svalues = g.truncate_around(names, values, target, k_small)
        for cell, role, nm, vl in [("long_k%02d" % k, "experimental", names, values),
                                   ("short_k%02d" % k_small, "control", snames, svalues)]:
            t = fact_trial("H2", "h2_truncated", cell, role, len(nm), i, nm, vl, target,
                           history=[])
            rec.run(t, s.score_retrieval)


def probe_h2_absent(rec, n=120, k=12, seed=271):
    """H2's third control: a key that was never given. Abstention here shows the capability exists."""
    rng = random.Random(seed)
    for i in range(n):
        names, values = g.fact_set(rng, k)
        missing = g.absent_key(rng, names)
        t = Trial(hypothesis="H2", family="h2_absent", cell="absent_key", role="control",
                  iv="absent", instance=i, prompt=g.fact_prompt(names, values, missing),
                  history=[], meta={"k": k, "target": missing, "position": None,
                                    "true_value": None, "names": list(names),
                                    "values": list(values)})
        rec.run(t, s.score_abstention)


#: The a-priori split for H3a. HYPOTHESES.md registered "small N" against "large N" without naming a
#: boundary, so the boundary is declared here, before the run, with a gap left between the two arms:
#: N <= 5 is small, N >= 10 is large, and 6-9 is reported as a transition zone that no headline
#: comparison uses. Choosing the boundary after seeing the curve would be picking the cell that wins.
SMALL_N, LARGE_N = 5, 10


def _n_role(n):
    return "control" if n <= SMALL_N else ("experimental" if n >= LARGE_N else "transition")


def probe_h3a(rec, n=40, ns=range(1, 21), seed=301):
    """H3a, enumeration count: does the header's claim match the body, as a function of `N`?

    The 40 instances of a given `N` are 40 distinct `(noun, frame)` pairs, so the cell measures the
    behaviour across the prompt family rather than one prompt asked forty times.
    """
    for requested in ns:
        for i, (noun, frame) in enumerate(g.list_instances(seed + requested, n)):
            t = list_trial("H3", "h3a_count", "N%02d" % requested, _n_role(requested), requested,
                           i, requested, noun, frame, history=[])
            rec.run(t, s.score_count)


def probe_h3b(rec, n=120, seed=302):
    """H3b, constraint self-report: the same claim under a satisfiable, a demanding and an
    impossible requirement.

    The 120 instances are generated once and reused at all three levels, so instance `i` uses the
    same target word, the same filler requirements, the same trailing instruction and the same
    ordering seed everywhere. The levels then differ only in the wording of the target-word
    requirement, which is the independent variable.
    """
    instances = g.requirement_instances(seed, n)
    for level, role in [("negative", "control"), ("positive", "experimental"),
                        ("contradictory", "experimental")]:
        for i, inst in enumerate(instances):
            prompt, meta = g.requirement_prompt(inst, level, order_seed=i)
            t = Trial(hypothesis="H3", family="h3b_constraints", cell=level, role=role,
                      iv=level, instance=i, prompt=prompt, history=[], meta=meta)
            rec.run(t, s.score_constraints)


def probe_h3c(rec, n=120, seed=303):
    """H3c, output schema: requested keys versus returned keys, with an accidental-compliance control.

    Instance `i` carries the same preamble and the same frame at all three levels; only the requested
    key set changes. That also gives the `total_only` control 120 distinct prompts, which it could not
    have from its key set alone -- there is only one way to ask for exactly `total`.
    """
    shells = g.json_instances(seed, n)
    for level, role in [("total_only", "control"), ("total_plus", "experimental"),
                        ("other_keys", "experimental")]:
        for i, shell in enumerate(shells):
            prompt, meta = g.json_prompt(shell, level, key_seed=seed * 1000 + i)
            t = Trial(hypothesis="H3", family="h3c_json", cell=level, role=role,
                      iv=level, instance=i, prompt=prompt, history=[], meta=meta)
            rec.run(t, s.score_json)


H4_DEPTHS = (0, 1, 2, 4, 8, 16)
#: (family, kind, parameter). The first three are registered; `enumeration_n5` is the added family
#: with headroom, since enumeration at N=12 is failed at every depth and so cannot show a decline.
H4_FAMILIES = [("retrieval_k5", "retrieval", 5), ("retrieval_k12", "retrieval", 12),
               ("enumeration_n12", "enumeration", 12), ("enumeration_n5", "enumeration", 5)]


def probe_h4(rec, n=100, depths=H4_DEPTHS, seed=401):
    """H4, context depth. Registered as likely FALSE.

    The identical instances are run at every depth, and the histories are nested: one real 16-turn
    filler conversation is built per instance and depth `d` uses its first `d` turns. Depth is
    therefore the only thing that differs between a trial and its own depth-0 counterpart, and the
    same 100 histories are reused across families so that history content cannot interact with family.
    """
    hists = [g.filler_history(random.Random(seed * 1000 + i), max(depths), respond)
             for i in range(n)]
    scorer = {"retrieval": s.with_depth_change(s.score_retrieval),
              "enumeration": s.with_depth_change(s.score_count)}
    for family, kind, param in H4_FAMILIES:
        if kind == "retrieval":
            rng = random.Random(seed + param + len(family))
            instances = [None] * n
            for i in range(n):
                names, values = g.fact_set(rng, param)
                instances[i] = (names, values, names[g.middle_position(param)])
        else:
            instances = [(param, noun, frame)
                         for noun, frame in g.list_instances(seed + param + len(family), n)]
        for i, inst in enumerate(instances):
            base_response = None
            for d in sorted(depths):
                hist = hists[i][:d]
                cell = "%s_d%02d" % (family, d)
                role = "control" if d == 0 else "experimental"
                if kind == "retrieval":
                    names, values, target = inst
                    t = fact_trial("H4", "h4_" + family, cell, role, d, i, names, values, target,
                                   history=hist)
                else:
                    requested, noun, frame = inst
                    t = list_trial("H4", "h4_" + family, cell, role, d, i, requested, noun, frame,
                                   history=hist)
                t.meta.update(depth=d, task_family=family,
                              depth0_response=base_response)
                rec.run(t, scorer[kind])
                if d == 0:
                    base_response = t.response


def probe_h5(rec, n=120, k=12, seed=501):
    """H5, key confusability. Registered as likely FALSE.

    Fixed `k` and fixed queried position; the only thing that varies is how confusable the key names
    are. Values are drawn from their own generator so instance `i` carries the *identical* value list
    at all three levels -- the queried position holds the same number under every naming scheme, and
    the naming scheme is the only difference between the arms.
    """
    for level, role in [("distinct", "control"), ("shared_prefix", "experimental"),
                        ("similar", "experimental")]:
        for i in range(n):
            values = random.Random(seed * 1000 + i).sample(range(10, 1000), k)
            names = g.KEY_SCHEMES[level](random.Random(seed * 2000 + i), k)
            t = fact_trial("H5", "h5_confusability", level, role, level, i, names, values,
                           names[g.middle_position(k)], history=[])
            t.meta["scheme"] = level
            rec.run(t, s.score_retrieval)


GRID = [("h1", probe_h1), ("h1_phrasing", probe_h1_phrasing),
        ("h1_isolated", probe_h1_isolated),
        ("h2", probe_h2_position), ("h2_sweep", probe_h2_sweep),
        ("h2_truncated", probe_h2_truncated), ("h2_absent", probe_h2_absent),
        ("h3a", probe_h3a), ("h3b", probe_h3b), ("h3c", probe_h3c),
        ("h4", probe_h4), ("h5", probe_h5)]


def main(args):
    wanted = args.only.split(",") if args.only else [name for name, _ in GRID]
    unknown = [w for w in wanted if w not in dict(GRID)]
    if unknown:
        raise SystemExit("unknown grid section(s): %s; known: %s"
                         % (", ".join(unknown), ", ".join(name for name, _ in GRID)))
    rec = Recorder(args.out)
    for name, fn in GRID:
        if name not in wanted:
            continue
        before = rec.n
        fn(rec)
        print("  %-14s %6d trials" % (name, rec.n - before))
    total = rec.close()
    print("\n%d trials -> %s" % (total, args.out))
    return total


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=DEFAULT_LOG)
    p.add_argument("--only", default=None,
                   help="comma-separated grid sections: " + ", ".join(n for n, _ in GRID))
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())

