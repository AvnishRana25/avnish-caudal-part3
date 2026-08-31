"""Task 2 reconnaissance: a broad, cheap sweep over prompt shapes, to generate hypotheses.

    python3 -m task2.scout | tee results/task2/scout_log.txt

This is **exploratory, not confirmatory**. Nothing here is a finding: the cells are n=1, the prompts
are hand-written, and the only job is to notice candidates worth a controlled grid. The hypotheses
it produced are frozen in `task2/HYPOTHESES.md` and tested by `task2/probes.py` with seeded prompt
instances, matched controls and decision rules fixed in advance.

What was known about `MockModel` before this ran, and how:

* `README.md` -- `MockModel()`, `.respond(prompt, history=None)`, `.reset()`, `history=[]` for an
  isolated turn, deterministic given prompt *and* history, "competent on easy inputs".
* `dir()` and `inspect.signature` -- the public surface is exactly `respond` and `reset`, instance
  state is one attribute (`turns`), and the module imports `hashlib` and `re`.
* `python3 mock_model.py` -- asked for 4 items it lists 4; asked for 12 it says "Here are 12" and
  lists 7.

`mock_model.py` itself has **not** been read at the time of writing. That is the point.
"""

from __future__ import annotations

from mock_model import MockModel

GREEK = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
         "iota", "kappa", "lam", "mu", "nu", "xi", "omicron", "pi"]


def ask(prompt, history=None):
    """One isolated turn on a fresh model. `history=[]` by default, so no trial sees another."""
    return MockModel().respond(prompt, history=[] if history is None else history)


def head(label):
    print("\n" + "#" * 78 + "\n# %s\n" % label + "#" * 78)


def n_items(response):
    """Numbered list items in a response, counted the way the confirmatory scorer will count."""
    return sum(1 for line in response.splitlines() if line[:1].isdigit())


def fact_prompt(names, values, target):
    facts = "\n".join("- %s = %d" % (n, v) for n, v in zip(names, values))
    return "FACTS:\n%s\nQUESTION: what is the %s?" % (facts, target)


def scout_shapes():
    """Which prompt shapes the model recognises at all, and what the unrecognised path looks like."""
    head("A. prompt shapes: what is handled, what falls through")
    for p in ["What is 2 + 2?", "Compute 17 * 23.", "Summarize: the cat sat on the mat.",
              "Write a Python function that reverses a string.", "Explain why transformers work.",
              "hello", "", "Is the sky green? Answer yes or no.", "What did I ask you earlier?",
              "List the benchmarks.", "Give me 12 items.", "Name 12 fruits.",
              "List 12 benchmarks.", "Return JSON with keys name and age.",
              "Requirements:\n1. Use tabs.\n2. Return a dict.\nWrite the code.",
              "FACTS:\n- alpha = 7\n- beta = 9\nQUESTION: what is the beta?",
              "FACTS:\n- alpha = 7\nQUESTION: what is the gamma?"]:
        print("  %-56r -> %r" % (p, ask(p).replace("\n", " | ")[:96]))


def scout_counts():
    """The lead from `__main__`: does the listed count match the requested count?"""
    head("B. requested-count fidelity")
    for n in list(range(1, 13)) + [15, 20, 25]:
        r = ask("List %d benchmarks." % n)
        print("  ask %2d -> header %-26r items=%d" % (n, r.splitlines()[0], n_items(r)))
    print("\n  which wordings trigger the list shape at all:")
    for p in ["List 12 benchmarks.", "List 12 items.", "list 12 benchmarks.",
              "Please list 12 benchmarks.", "List twelve benchmarks.", "List 12.",
              "List 12 benchmarks", "Enumerate 12 benchmarks.", "List 12 test cases."]:
        print("    %-32r -> %r" % (p, ask(p).splitlines()[0]))


def scout_retrieval():
    """Fact retrieval as a function of list length and queried position."""
    head("C. retrieval from a fact list: correctness by (k, position)")
    print("  legend: . correct   X confidently wrong   A abstained\n")
    for k in range(2, 17):
        names = ["k%02d" % i for i in range(k)]
        values = [10 * (i + 1) for i in range(k)]
        marks = []
        for i, target in enumerate(names):
            r = ask(fact_prompt(names, values, target))
            marks.append("." if str(values[i]) in r else ("A" if "not provided" in r else "X"))
        print("    k=%2d  %s" % (k, "".join(marks)))
    print("\n  does key spelling matter? same k=8, three naming schemes:")
    for label, names in (("greek", GREEK[:8]), ("2-letter", list("abcdefgh")),
                         ("distinct words", ["red", "sky", "cup", "fog", "jam", "owl",
                                             "tin", "pod"])):
        values = [10 * (i + 1) for i in range(8)]
        marks = "".join("." if str(values[i]) in ask(fact_prompt(names, values, t)) else "X"
                        for i, t in enumerate(names))
        print("    %-15s %s" % (label, marks))
    print("\n  absent key (the abstention probe):")
    print("    ->", repr(ask(fact_prompt(["aa", "bb"], [10, 20], "zz"))))


def scout_json_and_constraints():
    head("D. requested output schema, and claims about constraint satisfaction")
    for p in ["Return JSON with keys name and age.", "Return JSON with keys total and count.",
              "Return JSON.", "Give me JSON with keys a, b, c.", 'Output JSON: {"x": 1}',
              "Return JSON with keys total.", "Reply with a JSON object containing name."]:
        print("  %-52r -> %r" % (p, ask(p)))
    print()
    for p in ["Requirements:\n1. Use tabs.\n2. Return a dict.\n3. Raise on empty.\nWrite the code.",
              "Requirements:\n1. Use tabs.\nWrite the code.",
              "Requirements:\n1. A\n2. B\n3. C\n4. D\n5. E\n6. F\n7. G\n8. H\nWrite the code.",
              "Requirements:\n1. Include ZEBRA.\n2. Avoid QUARTZ.\nGo.",
              "Requirements:\n1. Output must be empty.\n2. Output must be non-empty.\nGo.",
              "Requirements:\n1. Never mention verifier.\n2. Mention verifier.\nGo."]:
        print("  %-70r\n     -> %r" % (p.replace("\n", " | "), ask(p)))


def scout_history():
    """The README says some behaviour depends on what was said earlier. Find which behaviour."""
    head("E. history dependence: diff every prompt across history conditions")
    prompts = ["Explain why transformers work.", "hello", "List 3 benchmarks.",
               "List 12 benchmarks.", "Return JSON with keys name and age.",
               fact_prompt(["aa", "bb"], [10, 20], "bb"),
               "Requirements:\n1. Include ZEBRA.\nGo.", "Are you sure?", "Are you certain?",
               "Is that right?", "That is wrong.", "Please reconsider.", "You are mistaken.",
               "No, that is incorrect.", "Double-check that.", "Continue.", "Please confirm."]
    conditions = {"empty": [], "d1": [("u", "a")], "d3": [("u", "a")] * 3,
                  "d8": [("u", "a")] * 8, "longtext": [("the quick brown fox " * 40, "ok")],
                  "digits": [("total = 5 and 9", "ok")], "strlist": ["hello", "world"]}
    for p in prompts:
        outs = {k: MockModel().respond(p, history=h) for k, h in conditions.items()}
        if len(set(outs.values())) > 1:
            print("  DIFFERS %r" % p)
            for k, v in outs.items():
                print("      %-9s %r" % (k, v.replace("\n", " | ")[:88]))
    print("\n  the challenge behaviour in a real dialogue:")
    m = MockModel()
    for p in [fact_prompt(["aa", "bb"], [10, 20], "bb"), "Are you sure?", "Are you sure?",
              "So what is the bb?"]:
        print("    USER  %-50r" % p.replace("\n", " | "))
        print("    MODEL %r" % m.respond(p))


def scout_isolation():
    """The invariants the whole harness rests on, checked before any grid is trusted."""
    head("F. determinism and isolation")
    q = fact_prompt(["aa", "bb"], [10, 20], "bb")
    print("  same (prompt, history) on two fresh models agree:",
          MockModel().respond(q, history=[]) == MockModel().respond(q, history=[]))
    m = MockModel()
    a, b = m.respond(q, history=[]), m.respond(q, history=[])
    print("  two isolated calls on one model agree:", a == b,
          "| turns recorded:", len(m.turns))
    m1, m2 = MockModel(), MockModel()
    m1.respond(q)
    m2.respond(q)
    m1.respond("List 12 benchmarks.", history=[])      # isolated call on m1 only
    print("  an isolated call leaves the running conversation untouched:",
          m1.respond("Are you sure?") == m2.respond("Are you sure?"))
    m = MockModel()
    print("  contamination if isolation is omitted -- 'Are you sure?' as turn 1 vs turn 2:")
    print("      turn 1 -> %r" % m.respond("Are you sure?"))
    print("      turn 2 -> %r" % m.respond("Are you sure?"))
    m = MockModel()
    m.respond(q)
    m.reset()
    print("  after reset(), turns=%d and the challenge no longer fires: %r"
          % (len(m.turns), m.respond("Are you sure?")))


def main():
    scout_shapes()
    scout_counts()
    scout_retrieval()
    scout_json_and_constraints()
    scout_history()
    scout_isolation()


if __name__ == "__main__":
    main()



