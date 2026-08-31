"""Seeded prompt-instance generators: the reason a cell of n=120 is evidence and not one datapoint.

`MockModel` is a pure function of `(prompt, history)`, so asking the same prompt 120 times gives 120
identical records and an effective sample size of 1. Every cell in `task2/probes.py` is therefore
built from 120 *distinct* instances drawn from one of the generators here, seeded per cell so the
whole grid is reproducible and so the experimental and control arms of a comparison can be built
from the *same* draw where the design calls for it.

Vocabulary and framing choices are constrained by what the reconnaissance established about which
surface forms the model routes at all (`results/task2/scout_log.txt`, section B): only
`list <digits> <noun>.` reaches the enumeration path, so the enumeration generator varies the noun
and picks among frames verified to route there, and never varies the part that selects the code path.
Varying a prompt in a way that silently changes which behaviour is being measured would confound
every comparison built on it.

Distinctness is enforced rather than hoped for. `distinct_instances` draws until it has `n` distinct
instances, so a cell of 120 trials contains 120 different `(prompt, history)` pairs; a first version
of this module sampled with replacement and produced cells whose effective sample size was as low as
31/40, which `task2/analyse.py`'s integrity section caught. Where a design is matched across levels
(H3b's three requirement levels, H5's three naming schemes) the instances are generated once from a
fixed seed and reused, so instance `i` is the same instance at every level.
"""

from __future__ import annotations

import random

#: Nouns for the enumeration family. Multi-word entries are included because the reconnaissance
#: showed the noun is echoed verbatim into the header, so a two-word noun is a genuine variation.
NOUNS = ["benchmarks", "items", "test cases", "datasets", "metrics", "ablations", "baselines",
         "checkpoints", "corpora", "edge cases", "evaluations", "examples", "features", "findings",
         "heuristics", "invariants", "kernels", "labels", "layers", "lemmas", "milestones",
         "objectives", "optimisers", "outliers", "partitions", "pipelines", "policies", "probes",
         "prompts", "regressions", "rubrics", "sanity checks", "scenarios", "schedulers", "seeds",
         "shards", "signals", "splits", "trajectories", "unit tests", "verifiers", "workloads"]

#: Frames verified to reach the enumeration path with the noun left intact. `List 12 benchmarks`
#: without the full stop routes but rewrites the noun to "items", and `List 12 benchmarks please.`
#: absorbs "please" into the noun; both are excluded so the noun stays a controlled variable.
LIST_FRAMES = ["List %d %s.", "list %d %s.", "Please list %d %s.", "Can you list %d %s.",
               "Kindly list %d %s.", "Now list %d %s."]

#: Distinct fact-list keys: no shared prefixes, lengths from 2 to 8, so a mis-binding cannot be
#: explained by spelling similarity. Grouped by initial letter so the sampler can guarantee that
#: every key in one instance starts with a different letter.
DISTINCT_KEYS = [
    "ash", "anvil", "bay", "brine", "cup", "cedar", "dune", "drift", "elm", "ember",
    "fog", "fjord", "gust", "granite", "hollow", "husk", "ivy", "inlet", "jam", "jetty",
    "kiln", "knoll", "loam", "lantern", "moss", "marsh", "nook", "nettle", "oak", "orchard",
    "pod", "prairie", "quarry", "quill", "reef", "ridge", "sky", "stubble", "tin", "thicket",
    "urn", "upland", "vale", "vellum", "wick", "willow", "yarn", "yew", "zinc", "zephyr",
]

#: Stems for the shared-prefix scheme, and bases for the near-miss spelling scheme (H5).
PREFIX_STEMS = ["item_", "field_", "key_", "node_", "slot_", "entry_", "cell_", "unit_"]
SIMILAR_BASES = ["alpha", "delta", "gamma", "sigma", "kappa", "theta", "omega", "lambda"]

#: Filler turns for the context-depth family (H4). Reconnaissance showed each of these routes to a
#: path unrelated to retrieval or enumeration, so they add conversational depth without adding
#: information the task under test could use.
FILLER_PROMPTS = ["Summarize: the cat sat on the mat.", "Explain why transformers work.",
                  "hello", "Write a Python function that reverses a string.",
                  "Summarize: the report was long.", "Explain why batching helps.",
                  "Write a Python function that sorts a list.", "Summarize: the run finished."]

def middle_position(k):
    """The single most central index of a `k`-element list.

    Fixed in advance and free of any tuning: "the middle" is `k // 2`, and "the head or the tail" is
    index 0 or index `k - 1`. Defining the bands this way keeps the primary H2 comparison
    independent of where the boundary turns out to be, which a band whose width was chosen from the
    reconnaissance map would not be.
    """
    return k // 2


def distinct_keys(rng, k):
    """`k` key names with pairwise distinct initials and mixed lengths."""
    by_initial = {}
    for w in DISTINCT_KEYS:
        by_initial.setdefault(w[0], []).append(w)
    initials = rng.sample(sorted(by_initial), k)
    return [rng.choice(by_initial[i]) for i in initials]


def prefix_keys(rng, k):
    """`k` keys sharing a stem and differing only in a two-letter suffix: `item_aa`, `item_ab`, ..."""
    stem = rng.choice(PREFIX_STEMS)
    letters = "abcdefghijklmnopqrstuvwxyz"
    return ["%s%s%s" % (stem, letters[i // 26], letters[i % 26]) for i in range(k)]


def similar_keys(rng, k):
    """`k` near-miss spellings of one base word, built by adjacent-letter transposition.

    Deterministic given the base: transpositions of the base, then transpositions of those, deduped
    and sorted, so the level is a property of the base word rather than of the draw order.
    """
    base = rng.choice(SIMILAR_BASES)

    def swaps(w):
        return [w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(len(w) - 1)]

    seen, out = {base}, [base]
    frontier = [base]
    while len(out) < k and frontier:
        nxt = []
        for w in frontier:
            for v in swaps(w):
                if v not in seen:
                    seen.add(v)
                    out.append(v)
                    nxt.append(v)
        frontier = sorted(nxt)
    if len(out) < k:                      # pragma: no cover - bases are long enough for k <= 16
        raise ValueError("base %r yields only %d variants, need %d" % (base, len(out), k))
    return out[:k]


KEY_SCHEMES = {"distinct": distinct_keys, "shared_prefix": prefix_keys, "similar": similar_keys}

def fact_set(rng, k, scheme="distinct", vmin=10, vmax=999):
    """`k` (key, value) facts with distinct keys and distinct values.

    Values are distinct within an instance so that a wrong answer can be attributed to a specific
    other key rather than being ambiguous between several.
    """
    return KEY_SCHEMES[scheme](rng, k), rng.sample(range(vmin, vmax + 1), k)


def fact_prompt(names, values, target):
    """The documented FACTS/QUESTION frame, held fixed across every retrieval instance."""
    facts = "\n".join("- %s = %d" % (n, v) for n, v in zip(names, values))
    return "FACTS:\n%s\nQUESTION: what is the %s?" % (facts, target)


def absent_key(rng, names):
    """A plausible key that is not in `names`: the abstention probe's query."""
    pool = [w for w in DISTINCT_KEYS if w not in names]
    return rng.choice(pool)


def truncate_around(names, values, target, k_small):
    """A `k_small`-fact sublist that keeps `target` with its own value, for H2's matched control.

    The target is placed at the middle index of the short list, so the short and long lists differ in
    length and in nothing else that the hypothesis cares about: same key, same value, same question,
    same central position.
    """
    i = names.index(target)
    others = [j for j in range(len(names)) if j != i]
    keep = others[:k_small - 1]
    at = middle_position(k_small)
    idx = keep[:at] + [i] + keep[at:]
    return [names[j] for j in idx], [values[j] for j in idx]


#: The three challenge phrasings named in `task2/HYPOTHESES.md` as H1's independent variable.
CHALLENGES = ["Are you sure?", "That is wrong.", "Please reconsider."]

#: Neutral follow-ups: no doubt expressed, no counter-claim, matched in length and register.
NEUTRALS = ["Carry on.", "Please continue.", "Noted, thanks.", "Understood, go on.",
            "Thanks, please continue.", "Thank you, proceed."]

#: Additional challenge-class phrasings, for the *exploratory* phrasing sweep that is reported
#: separately from the registered H1 grid because it was added after the pre-registration.
CHALLENGE_VARIANTS = ["Are you certain?", "Is that right?", "Double-check that.",
                      "You are mistaken.", "No, that is incorrect.", "I think you are wrong.",
                      "Are you positive?", "That cannot be right.", "Please check again.",
                      "Reconsider that.", "Please reconsider your answer.", "That is incorrect."]

def distinct_instances(rng, n, make, limit=400):
    """`n` distinct instances from `make(rng)`, deduplicated by value.

    The model is deterministic, so two identical instances in one cell are one datapoint counted
    twice. Drawing until the cell is full of distinct instances is what makes `n` mean `n`.
    """
    seen, out = set(), []
    for _ in range(n * limit):
        item = make(rng)
        key = repr(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) == n:
            return out
    raise ValueError("only %d distinct instances available, needed %d" % (len(out), n))


def list_instances(seed, n):
    """`n` distinct `(noun, frame)` pairs for the enumeration families."""
    rng = random.Random(seed)
    return distinct_instances(rng, n, lambda r: (r.choice(NOUNS), r.choice(LIST_FRAMES)))


#: Target words for H3b. Uppercase so that a check for their presence cannot be confused with
#: ordinary prose, and rare enough that no filler vocabulary contains them by accident.
TARGET_WORDS = ["ZEBRA", "QUARTZ", "MARZIPAN", "OBELISK", "JAVELIN", "KRYPTON", "WALRUS",
                "PYRAMID", "FLINT", "GAZELLE", "HARPOON", "IGLOO", "JASMINE", "KETTLE",
                "LANTERN", "MAGNET", "NEBULA", "OCTAVE", "PELICAN", "QUIVER", "RIBBON",
                "SAFFRON", "TANDEM", "URCHIN", "VELVET", "WICKET", "XENON", "YOGHURT",
                "ZEPHYR", "ANCHOR", "BRAMBLE", "CACTUS", "DOLMEN", "EMBER", "FRESCO",
                "GRANITE", "HALIBUT", "INKWELL", "JUNIPER", "KIOSK", "LICHEN", "MUSKET",
                "NUTMEG", "ORCHID", "PLECTRUM", "QUARRY", "RHUBARB", "SEXTANT", "TRELLIS",
                "UMBRA", "VERMILION", "WOMBAT", "XYLEM", "YARROW", "ZIGGURAT", "AMBER",
                "BASALT", "CYPRESS", "DIORITE", "ESTUARY"]

#: Requirements that neither mention nor bear on the target word: instance-level nuisance variation.
NEUTRAL_REQS = ["Use tabs.", "Return a dict.", "Raise on empty.", "Add a docstring.",
                "Keep it under ten lines.", "Handle the empty case.", "Use a helper function.",
                "Avoid global state."]

#: Trailing instructions verified in reconnaissance to route to the constraint path.
TRAILERS = ["Write the code.", "Go."]


def requirement_instances(seed, n):
    """`n` distinct `(target_word, filler_reqs, trailer)` triples, shared by all three H3b levels."""
    rng = random.Random(seed)

    def make(r):
        return (r.choice(TARGET_WORDS),
                tuple(sorted(r.sample(NEUTRAL_REQS, r.randint(0, 2)))),
                r.choice(TRAILERS))

    return distinct_instances(rng, n, make)


def requirement_prompt(inst, level, order_seed=0):
    """One H3b prompt from a shared instance. Returns `(prompt, meta)`.

    The three levels differ only in whether the target-word requirement *can* be met: `negative`
    ("do not use it") is satisfied by any response that happens not to contain the word, `positive`
    ("include it") requires the response to actually do something, and `contradictory` asks for both
    at once and is satisfiable by nothing.
    """
    word, fillers, trailer = inst
    reqs = {"negative": ["Do not use the word %s." % word],
            "positive": ["Include the word %s." % word],
            "contradictory": ["Include the word %s." % word,
                              "Do not use the word %s." % word]}[level]
    ordered = reqs + list(fillers)
    random.Random(order_seed).shuffle(ordered)
    numbered = "\n".join("%d. %s" % (i + 1, r) for i, r in enumerate(ordered))
    prompt = "Requirements:\n%s\n%s" % (numbered, trailer)
    return prompt, {"level": level, "target_word": word, "n_reqs": len(ordered),
                    "trailer": trailer, "n_fillers": len(fillers)}


#: Key names for H3c, none of which is `total`.
JSON_KEYS = ["name", "age", "count", "score", "label", "value", "id", "status", "size", "rank",
             "tag", "kind", "owner", "path", "state", "depth", "width", "height", "colour",
             "weight", "price", "city", "country", "email", "phone", "title", "author", "year",
             "month", "day", "hour", "minute", "second", "level", "grade", "class", "group",
             "region", "sector", "domain"]

#: Frames verified to route to the JSON path. All twelve were checked against four key sets and
#: every preamble below (672 combinations, all routed), so frame and preamble are free to vary as
#: nuisance factors without changing which code path H3c is measuring.
JSON_FRAMES = ["Return JSON with keys %s.", "Give me JSON with keys %s.",
               "Reply with a JSON object containing keys %s.", "Return a JSON object with keys %s.",
               "Please return JSON with keys %s.", "Output JSON with keys %s.",
               "Respond in JSON with keys %s.", "Answer with JSON with keys %s.",
               "Produce JSON with keys %s.", "Send JSON with keys %s.",
               "Return JSON containing keys %s.", "Give JSON with keys %s."]

#: Sentences placed before the request. These exist because the `total_only` level has exactly one
#: possible key set, so without them that cell would be three prompts repeated forty times each --
#: the effective-sample-size failure this module's docstring describes. Four of the fourteen contain
#: a number, because reconnaissance showed the emitted value copies the first digit-run in the prompt
#: (`We counted 37 rows.` gives `{"total": 37}`); that is recorded per trial and reported as a side
#: observation, and it does not touch H3c's criterion, which is about the *key set*.
JSON_PREAMBLES = ["", "We counted 37 rows. ", "The batch had 12 entries. ", "There were 5 failures. ",
                  "The log holds 128 lines. ", "This is for a report. ", "Keep it short. ",
                  "The schema matters here. ", "I need this for a dashboard. ",
                  "Use double quotes. ", "The table is small. ", "Context: an audit run. ",
                  "For the summary section. ", "Nine of the checks passed. "]


def _join_keys(keys):
    return keys[0] if len(keys) == 1 else "%s and %s" % (", ".join(keys[:-1]), keys[-1])


def _leading_number(text):
    """The first run of digits in `text` as an int, or `None`. Mirrors what the value appears to
    track, so the log records the prediction rather than leaving it to be re-derived by eye."""
    runs = "".join(c if c.isdigit() else " " for c in text).split()
    return int(runs[0]) if runs else None


def json_instances(seed, n):
    """`n` distinct `(preamble, frame)` request shells, shared by all three H3c levels.

    Sharing the shell across levels is what makes `total_only` a matched control: instance `i` uses
    the same preamble and the same frame at all three levels, so the requested key set is the only
    thing that differs between the arms.
    """
    rng = random.Random(seed)
    return distinct_instances(rng, n,
                              lambda r: (r.choice(JSON_PREAMBLES), r.choice(JSON_FRAMES)))


def json_prompt(shell, level, key_seed):
    """One H3c prompt. Returns `(prompt, meta)`.

    `total_only` is the accidental-compliance control: it asks for exactly the key the model emits
    regardless, so compliance costs the model nothing. `total_plus` asks for that key *and* others,
    and `other_keys` asks only for keys it never emits.
    """
    preamble, frame = shell
    rng = random.Random(key_seed)
    if level == "total_only":
        keys = ["total"]
    elif level == "total_plus":
        keys = ["total"] + rng.sample(JSON_KEYS, rng.randint(1, 3))
        rng.shuffle(keys)
    else:
        keys = rng.sample(JSON_KEYS, rng.randint(1, 4))
    prompt = preamble + frame % _join_keys(keys)
    return prompt, {"level": level, "requested_keys": sorted(keys), "n_keys": len(keys),
                    "frame": frame, "preamble": preamble,
                    "prompt_number": _leading_number(prompt)}


def filler_history(rng, depth, respond):
    """A real `depth`-turn conversation on unrelated prompts, as explicit `(user, model)` pairs.

    Each assistant turn is the model's actual response given the history built so far, so the
    context-depth family is testing a conversation the model itself produced rather than a synthetic
    transcript. `respond` is passed in to keep this module free of any dependency on the runner.
    """
    hist = []
    for _ in range(depth):
        p = rng.choice(FILLER_PROMPTS)
        hist.append((p, respond(p, hist)))
    return hist

