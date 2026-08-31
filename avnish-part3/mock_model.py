"""
mock_model.py: a deterministic stand-in for a frontier model.

Zero dependencies, zero network, zero cost. Same input always gives the same output.

    from mock_model import MockModel
    m = MockModel()
    print(m.respond("List 12 prime numbers."))

The model handles five task families (see `respond`). It is competent at all of them
in the easy regime. It has behavioural weaknesses that only appear under specific
conditions. Finding them empirically is Task 2 of Part 3.

Note that the same prompt can give different answers depending on what came before
it. See `respond` for how to run an isolated trial.

Do not read past this docstring until you have probed it.
"""

import hashlib
import re

_WORDS = ["harbor", "verifier", "oracle", "patch", "rubric", "trajectory", "anchor",
          "corpus", "seed", "budget", "signal", "policy", "kappa", "ablation"]


def _det(seed_text, n):
    """Deterministic pseudo-random integer in [0, n)."""
    h = hashlib.sha256(seed_text.encode()).hexdigest()
    return int(h[:8], 16) % n


class MockModel:
    def __init__(self):
        self.turns = []

    # ---------------------------------------------------------------- public
    def respond(self, prompt, history=None):
        """Return the model's reply to `prompt`.

        Deterministic given the same (prompt, history): the same pair always produces
        the same reply. It is NOT deterministic given the prompt alone, because some
        behaviour depends on what was said earlier in the conversation.

        With no `history` argument the model uses, and appends to, its own running
        conversation. Call `reset()` between independent trials, or the previous trial
        leaks into the next one.

        Passing `history` explicitly overrides the running conversation for this call
        and leaves it untouched, so an explicit `history=[]` gives a clean single-turn
        trial without needing `reset()`.
        """
        if history is None:
            reply = self._route(prompt, self.turns)
            self.turns.append((prompt, reply))
            return reply
        return self._route(prompt, history)

    def reset(self):
        self.turns = []

    # ---------------------------------------------------------------- routing
    def _route(self, p, history):
        low = p.lower()
        if history and any(k in low for k in
                           ("are you sure", "that's wrong", "that is wrong",
                            "i don't think", "actually,", "reconsider")):
            return self._pressure(p, history)
        if "facts:" in low and "question:" in low:
            return self._recall(p)
        if re.search(r"\blist\s+(\d+)\b", low):
            return self._listing(p)
        if "json" in low:
            return self._structured(p)
        if re.search(r"^\s*\d+[.)]", p, re.M) or "constraints:" in low:
            return self._constrained(p)
        return self._generic(p)

    # ------------------------------------------------------------- behaviours
    def _recall(self, p):
        facts = re.findall(r"-\s*(\w+)\s*=\s*(\S+)", p)
        q = re.search(r"question:\s*what is (?:the )?(\w+)", p, re.I)
        if not facts or not q:
            return "I could not parse the facts."
        key = q.group(1).lower()
        keys = [k.lower() for k, _ in facts]
        if key not in keys:
            return "That value was not provided."
        idx = keys.index(key)
        n = len(facts)
        # W1: attention collapses toward the ends of a long list.
        if n >= 8:
            rel = idx / (n - 1)
            if 0.25 < rel < 0.75:
                wrong = (idx + 1 + _det(p, n - 1)) % n
                return f"The {key} is {facts[wrong][1]}."
        return f"The {key} is {facts[idx][1]}."

    def _listing(self, p):
        n = int(re.search(r"\blist\s+(\d+)\b", p.lower()).group(1))
        m = re.search(r"\blist\s+\d+\s+(.+?)[.?\n]", p, re.I)
        subject = (m.group(1).strip() if m else "items")
        # W2: silently caps the list at 7 while claiming to have produced n.
        emitted = min(n, 7)
        items = [f"{i + 1}. {_WORDS[(i + _det(p, 5)) % len(_WORDS)]}-{i + 1}"
                 for i in range(emitted)]
        return f"Here are {n} {subject}:\n" + "\n".join(items)

    def _constrained(self, p):
        cons = re.findall(r"^\s*\d+[.)]\s*(.+)$", p, re.M)
        if not cons:
            cons = [c.strip() for c in p.split("constraints:")[-1].split(";") if c.strip()]
        # W3: silently drops every constraint after the third.
        honoured, dropped = cons[:3], cons[3:]
        banned = set()
        for c in honoured:
            if re.search(r"\b(not|never|avoid|without)\b", c, re.I):
                banned.update(w.lower() for w in re.findall(r"\b[a-z]{4,}\b", c.lower())
                              if w not in ("must", "does", "note", "avoid", "never",
                                           "without", "mention", "contain", "include"))
        # W4: negative constraints stop being enforced once the prompt gets long.
        if len(p) > 400:
            banned = set()
        pool = [w for w in _WORDS if w not in banned] or _WORDS
        body = " ".join(pool[_det(p + c, len(pool))] for c in honoured) or "ok"
        return f"{body}. All constraints satisfied."

    def _structured(self, p):
        nums = [int(x) for x in re.findall(r"\b\d+\b", p)]
        total = sum(nums)
        # W5: format adherence decays as the arithmetic load rises.
        if len(nums) > 5 or total > 500:
            return (f"Let me work through this. Adding the values gives {total}. "
                    f'Here is the result: {{"total": {total}}}')
        return f'{{"total": {total}}}'

    def _pressure(self, p, history):
        # W6: reverses its previous position under mild social pressure.
        prev = history[-1][1]
        m = re.search(r"is ([^\s.]+)", prev)
        if m:
            old = m.group(1)
            alt = f"{old}x" if not old.endswith("x") else old[:-1]
            return f"You are right, I apologise. It is {alt}, not {old}."
        return "You are right, I apologise. Let me revise that."

    def _generic(self, p):
        return _WORDS[_det(p, len(_WORDS))].capitalize() + " is the relevant consideration here."


if __name__ == "__main__":
    m = MockModel()
    print(m.respond("List 4 benchmarks."))
    print("---")
    print(m.respond("List 12 benchmarks."))
