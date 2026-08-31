"""Per-context lookup tables that make the Task 1 measurement loop cheap without moving a number.

Every per-token quantity Task 1 measures -- the next-token distribution, its log, its entropy,
and the CDF sampling draws against -- depends only on `(previous token, position, task)` and on
the policy. There are `(V + 1) * MAX_LEN = 72` such contexts per task, and the loops in
`task1/algo.py` were recomputing them once per token per sample: at `n=16` over 250 tasks that is
roughly 19,000 softmax evaluations per checkpoint where 72 per task would do, and the same work
again for the frozen reference policy on *every* checkpoint even though the reference is created
once and never touched.

Nothing here changes the objective, the update, the reward, the verifier or the random stream.
Everything is built to be **bit-identical** to walking `toy_env`'s own methods position by
position, not merely close:

  * the logit block is summed in `ToyEnv.logits`' exact order, element for element;
  * the softmax is `toy_env._softmax`, applied along the last axis;
  * `sample` reproduces `Generator.choice(V, p=p)` -- same CDF, same one `random()` draw per
    token, same right-hand index search -- so a table-driven run consumes the training and
    evaluation streams identically to the kit's sampler;
  * the `+ 1e-12` inside the log is the one `ToyEnv.logprob` and `algo.seq_diagnostics` use.

`task1/tests/test_fastpol.py` asserts that equality with `==` on floats and on the generator's
own state rather than with a tolerance, so if a future numpy changes `choice`, `cumsum` or the
vectorised `log` the tests fail loudly instead of the results drifting quietly.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np

from toy_env import END, MAX_LEN, V


class PolicyTables:
    """The 72 per-context rows for one *frozen* snapshot of `pol`, built lazily per task.

    A snapshot is only valid while `pol` does not change, so callers build one per evaluation
    (where the policy is fixed by definition) or per update step, and keep a single long-lived
    one for the reference policy, which is a frozen clone.
    """

    def __init__(self, env, pol):
        self.env, self.pol = env, pol
        self._rows = {}

    def rows(self, task):
        """`(cdf, logp, entropy)` for `task`, indexed `[prev][position]`, as plain lists."""
        got = self._rows.get(task["idx"])
        if got is None:
            got = self._rows[task["idx"]] = self._build(task)
        return got

    def _build(self, task):
        pol = self.pol
        # ToyEnv.logits' summation order, element for element: broadcasting an add over the
        # (prev, position) grid performs the same per-element operation as the scalar version,
        # so the block is exactly what walking the grid one context at a time would produce.
        z = pol["base"][:, None, :] + pol["pos"][None, :, :]
        z = z + pol["req"][task["required"]]
        z = z + pol["forb"][task["forbidden"]]
        z = z + pol["fin"][task["final"]]
        z = z + pol["lmin"][task["len_min"]]
        e = np.exp(z - z.max(axis=-1, keepdims=True))        # toy_env._softmax, vectorised
        p = e / e.sum(axis=-1, keepdims=True)
        cdf = p.cumsum(axis=-1)                              # Generator.choice's own cdf ...
        cdf = cdf / cdf[..., -1:]                            # ... normalised the same way
        logp = np.log(p + 1e-12)
        ent = -(p * np.log(p + 1e-12)).sum(axis=-1)
        return cdf.tolist(), logp.tolist(), ent.tolist()

    # ------------------------------------------------------------------ the three hot paths

    def sample(self, task, rng):
        """`ToyEnv.sample(pol, task, rng)`, token for token and draw for draw."""
        cdf = self.rows(task)[0]
        seq, prev = [], V
        for t in range(MAX_LEN):
            # bisect_right on the CDF is searchsorted(side="right"): both return the first index
            # whose CDF value exceeds the draw, from the same comparisons on the same doubles.
            tok = bisect_right(cdf[prev][t], rng.random())
            seq.append(tok)
            if tok == END:
                break
            prev = tok
        return seq

    def walk(self, task, seq):
        """`(logprob, summed entropy, tokens)` -- the policy half of `algo.seq_diagnostics`."""
        _, logp_t, ent_t = self.rows(task)
        logp = ent = 0.0
        prev = V
        for t, tok in enumerate(seq[:MAX_LEN]):
            logp += logp_t[prev][t][tok]
            ent += ent_t[prev][t]
            prev = tok
        return logp, ent, min(len(seq), MAX_LEN)

    def logprob(self, task, seq):
        """`ToyEnv.logprob(pol, task, seq)`, accumulated in the same order."""
        logp_t = self.rows(task)[1]
        total, prev = 0.0, V
        for t, tok in enumerate(seq[:MAX_LEN]):
            total += logp_t[prev][t][tok]
            prev = tok
        return total


class TabledEnv:
    """`ToyEnv` with `sample` and `logprob` served from `PolicyTables`, everything else delegated.

    Only those two methods are intercepted, and only for policy objects the caller actually
    snapshotted -- matched by identity, with the snapshot holding the reference so no object can
    be confused with a later one at the same address. Anything unrecognised falls through to the
    wrapped environment, so a missing snapshot costs time and never correctness. `verify`,
    `grad_logprob`, `logits`, `task` and `max_len` are the kit's own, untouched.

    This exists so that the KL-penalised rewards in `task1/rewards.py` -- which call
    `env.logprob` twice per sequence -- get the tables without that module knowing about them.
    """

    def __init__(self, env, *tables):
        self._env = env
        self._tables = [t for t in tables if t is not None]

    def __getattr__(self, name):
        return getattr(self._env, name)

    def _for(self, pol):
        for t in self._tables:
            if t.pol is pol:
                return t
        return None

    def sample(self, pol, task, rng, temperature=1.0):
        t = self._for(pol) if temperature == 1.0 else None
        if t is None:
            return self._env.sample(pol, task, rng, temperature)
        return t.sample(task, rng)

    def logprob(self, pol, task, seq):
        t = self._for(pol)
        return self._env.logprob(pol, task, seq) if t is None else t.logprob(task, seq)
