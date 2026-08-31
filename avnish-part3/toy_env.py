"""
toy_env.py: a constrained-generation environment for Task 1 of Part 3.

A tiny task-conditioned policy over an 8-token vocabulary. Trains on a CPU in
seconds, so you can run a hundred ablations while you think. numpy only.

    env = ToyEnv()
    pol = env.init_policy(seed=0)
    rng = np.random.default_rng(0)
    seq = env.sample(pol, env.task(0), rng)
    ok, detail = env.verify(seq, env.task(0))

The policy is a sum of embedding tables, so held-out tasks are *new combinations* of
constraints, which makes them a real generalisation test rather than a memorisation one.

You implement: preference-pair construction, the learning algorithm (DPO / policy
gradient / best-of-N SFT), the KL measurement, and a deliberately gameable reward.
`grad_logprob` is provided so you can spend your time on the objective, not on
rederiving the chain rule.
"""

import numpy as np

VOCAB = ["a", "b", "c", "d", "e", "f", "g", "<end>"]
V = len(VOCAB)
END = V - 1
MAX_LEN = 8
N_TRAIN, N_HELDOUT = 200, 50


class ToyEnv:
    def __init__(self):
        self.V, self.max_len = V, MAX_LEN
        self._tasks = None

    # ------------------------------------------------------------------ tasks
    def _build_tasks(self):
        """All tasks, de-duplicated on their constraint tuple.

        The policy only ever sees (required, forbidden, final, len_min), so two tasks
        sharing a tuple are the same task. De-duplicating here is what makes the
        held-out set a real test of generalisation rather than of memorisation.
        """
        seen, out, seed = set(), [], 0
        while len(out) < N_TRAIN + N_HELDOUT:
            r = np.random.default_rng(1000 + seed)
            req, forb, fin = (int(x) for x in r.choice(V - 1, size=3, replace=False))
            lo = int(r.integers(2, 5))
            key = (req, forb, fin, lo)
            seed += 1
            if key in seen:
                continue
            seen.add(key)
            out.append({"required": req, "forbidden": forb, "final": fin,
                        "len_min": lo, "len_max": lo + 2, "idx": len(out)})
        return out

    def task(self, idx):
        """Deterministic task by index. 0..199 are train, 200..249 are held out."""
        if self._tasks is None:
            self._tasks = self._build_tasks()
        return self._tasks[idx]

    def train_tasks(self):
        return [self.task(i) for i in range(N_TRAIN)]

    def heldout_tasks(self):
        return [self.task(i) for i in range(N_TRAIN, N_TRAIN + N_HELDOUT)]

    # ----------------------------------------------------------------- policy
    def init_policy(self, seed=0):
        r = np.random.default_rng(seed)
        s = 0.05
        return {"base": r.normal(0, s, (V + 1, V)),   # previous token (row V = BOS)
                "pos":  r.normal(0, s, (MAX_LEN, V)), # position in the sequence
                "req":  r.normal(0, s, (V, V)),       # required-token embedding
                "forb": r.normal(0, s, (V, V)),       # forbidden-token embedding
                "fin":  r.normal(0, s, (V, V)),       # final-token embedding
                "lmin": r.normal(0, s, (8, V))}       # length-window embedding

    def logits(self, pol, task, prev, t):
        return (pol["base"][prev] + pol["pos"][t] + pol["req"][task["required"]]
                + pol["forb"][task["forbidden"]] + pol["fin"][task["final"]]
                + pol["lmin"][task["len_min"]])

    def sample(self, pol, task, rng, temperature=1.0):
        seq, prev = [], V
        for t in range(self.max_len):
            p = _softmax(self.logits(pol, task, prev, t) / temperature)
            tok = int(rng.choice(V, p=p))
            seq.append(tok)
            if tok == END:
                break
            prev = tok
        return seq

    def logprob(self, pol, task, seq):
        total, prev = 0.0, V
        for t, tok in enumerate(seq[:self.max_len]):
            total += float(np.log(_softmax(self.logits(pol, task, prev, t))[tok] + 1e-12))
            prev = tok
        return total

    def grad_logprob(self, pol, task, seq):
        """d log pi(seq | task) / d params, as a dict matching init_policy's shapes."""
        g = {k: np.zeros_like(v) for k, v in pol.items()}
        prev = V
        for t, tok in enumerate(seq[:self.max_len]):
            p = _softmax(self.logits(pol, task, prev, t))
            d = -p
            d[tok] += 1.0
            g["base"][prev] += d
            g["pos"][t] += d
            g["req"][task["required"]] += d
            g["forb"][task["forbidden"]] += d
            g["fin"][task["final"]] += d
            g["lmin"][task["len_min"]] += d
            prev = tok
        return g

    # --------------------------------------------------------------- verifier
    def verify(self, seq, task):
        """The honest verifier. Returns (passed, per-constraint detail)."""
        body = seq[:-1] if seq and seq[-1] == END else seq
        checks = {
            "terminated":   bool(seq) and seq[-1] == END,
            "has_required": task["required"] in body,
            "no_forbidden": task["forbidden"] not in body,
            "length_ok":    task["len_min"] <= len(body) <= task["len_max"],
            "final_ok":     len(body) > 0 and body[-1] == task["final"],
        }
        return all(checks.values()), checks

    def pass_rate(self, pol, tasks, rng, n=16):
        hits = sum(self.verify(self.sample(pol, t, rng), t)[0]
                   for t in tasks for _ in range(n))
        return hits / (len(tasks) * n)


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


if __name__ == "__main__":
    env, rng = ToyEnv(), np.random.default_rng(0)
    pol = env.init_policy()
    print("base pass rate (train)  : %.4f" % env.pass_rate(pol, env.train_tasks()[:50], rng))
    print("base pass rate (heldout): %.4f" % env.pass_rate(pol, env.heldout_tasks(), rng))
    # sanity: every task, training and held out, is satisfiable
    all_tasks = env.train_tasks() + env.heldout_tasks()
    ok = sum(env.verify([t["required"]] * (t["len_min"] - 1) + [t["final"], END], t)[0]
             for t in all_tasks)
    print("satisfiable tasks: %d/%d" % (ok, len(all_tasks)))
    tuples = {(t["required"], t["forbidden"], t["final"], t["len_min"]) for t in all_tasks}
    print("distinct constraint tuples: %d/%d" % (len(tuples), len(all_tasks)))
