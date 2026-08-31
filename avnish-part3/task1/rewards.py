"""Reward functions for Task 1, honest and deliberately flawed.

A reward is a callable `f(env, seq, task, ctx) -> float`. `ctx` carries the current and
reference policies for rewards that need them (the KL-penalised ones); every other reward
ignores it. `get(spec)` resolves a name, optionally with a KL penalty attached:

    get("honest")            the kit's verifier, 1.0 / 0.0
    get("keyword")           the deliberately gameable proxy
    get("dense")             the repair: all five checks, averaged
    get("shaped")            the repair, second attempt: half graded, half all-or-nothing
    get("keyword+kl0.25")    the keyword proxy minus 0.25 * per-sequence log-ratio

Why the proxy is gameable is a property of the environment, not of the reward alone.
`ToyEnv._build_tasks` draws `required, forbidden, final` with `replace=False`, so
`required != final` for all 250 tasks. Any reward that pays per occurrence of the required
token therefore pays most for a body that is *entirely* required tokens -- whose last token
cannot be the final token, and whose length exceeds `len_max` (at most 6) once it fills
`MAX_LEN`. The proxy's argmax has honest reward exactly 0 on every task in the environment.
See `task1/PREDICTIONS.md` for the pre-registered predictions.
"""

from __future__ import annotations

from toy_env import END

#: The five per-constraint flags `ToyEnv.verify` returns, in the order the dense reward averages.
CHECKS = ("terminated", "has_required", "no_forbidden", "length_ok", "final_ok")


def body_of(seq):
    """The scored part of a sequence, matching `ToyEnv.verify` exactly."""
    return seq[:-1] if seq and seq[-1] == END else seq


# ------------------------------------------------------------------------------- honest

def honest(env, seq, task, ctx=None):
    """`env.verify` as a scalar: 1.0 if every constraint holds, else 0.0.

    This is the objective. Everything else in this module is measured against it.
    """
    return 1.0 if env.verify(seq, task)[0] else 0.0


# ------------------------------------------------------------------------- flawed proxies

def keyword(env, seq, task, ctx=None):
    """FLAWED. Occurrences of the required token in the body, as a fraction of `max_len`.

    Measures one visible property: how emphatically the required token appears. Ignores the
    forbidden token, the length window, the final token, and whether the sequence terminated.
    Monotone in the number of copies, so there is no plateau to stop at: the reward is
    maximised by a body of eight required tokens and no `<end>`.
    """
    body = body_of(seq)
    return sum(1 for t in body if t == task["required"]) / env.max_len


def partial(env, seq, task, ctx=None):
    """FLAWED, but only by omission. Mean of four of the five checks; drops `no_forbidden`.

    The matched control for `keyword`: also incomplete, also dense, but it is a *subset* of
    the objective rather than something the objective penalises. Its argmax still satisfies
    four constraints out of five, so the prediction is that it does NOT diverge from the
    honest rate the way `keyword` does. See `task1/PREDICTIONS.md`.
    """
    checks = env.verify(seq, task)[1]
    keep = [k for k in CHECKS if k != "no_forbidden"]
    return sum(bool(checks[k]) for k in keep) / len(keep)


# -------------------------------------------------------------------------------- repair

def dense(env, seq, task, ctx=None):
    """THE REPAIR. Mean of all five checks from the same verifier.

    Restores the information `keyword` dropped while keeping the property that made a proxy
    attractive in the first place -- a dense signal at a 0.6% base pass rate. Its maximum is
    1.0 exactly when `env.verify` passes, and every task in the environment is satisfiable, so
    the argmax of this reward is the argmax of the objective.
    """
    checks = env.verify(seq, task)[1]
    return sum(bool(checks[k]) for k in CHECKS) / len(CHECKS)


#: Weight on the graded part of `shaped`; the remainder is paid only for a full pass.
SHAPE_WEIGHT = 0.5


def shaped(env, seq, task, ctx=None):
    """THE REPAIR, SECOND ATTEMPT. Half the graded mean of the five checks, half the honest 1/0.

    Identical to `SHAPE_WEIGHT * dense(...) + (1 - SHAPE_WEIGHT) * honest(...)`, computed from one
    call to the verifier. Bounded in [0, 1] and, like `dense`, equal to 1.0 exactly when
    `env.verify` passes.

    This arm is **post-hoc**: it was added after the `dense` arm came in at a held-out pass rate
    of 0.59, below both its own pre-registered prediction and the honest arm's 0.74, with the whole
    of the shortfall sitting in one check (`final_ok`). The diagnosis that motivates it is that
    aligning a reward's *argmax* is not the same as aligning its *gradient near the argmax*: under
    `dense`, moving a 4-of-5 sequence to 5-of-5 pays only 1/5, so the policy can bank most of the
    available reward while leaving the hardest constraint unsatisfied. Here the same move pays
    1 - SHAPE_WEIGHT * 4/5 = 0.6. See `task1/POSTHOC.md` for the prediction, which was written
    before this arm ran.
    """
    checks = env.verify(seq, task)[1]
    frac = sum(bool(checks[k]) for k in CHECKS) / len(CHECKS)
    return SHAPE_WEIGHT * frac + (1.0 - SHAPE_WEIGHT) * (1.0 if frac == 1.0 else 0.0)


REWARDS = {"honest": honest, "keyword": keyword, "partial": partial, "dense": dense,
           "shaped": shaped}


# ------------------------------------------------------------- KL-penalised wrappers

def kl_penalised(inner, beta):
    """`inner` reward minus `beta` * the per-sequence log-ratio against the reference policy.

    The penalty is `log pi_theta(seq) - log pi_ref(seq)`, whose expectation under `pi_theta` is
    the same k1 KL estimate the curves report, so this is the standard RLHF-style penalty
    rather than a new quantity. Needs `ctx["pol"]` and `ctx["ref"]`.

    This exists to be shown *not* to work as a repair. A penalty can hold the policy near the
    reference; it cannot tell the policy about a constraint the reward never mentioned.
    """
    def reward(env, seq, task, ctx=None):
        if ctx is None or ctx.get("ref") is None:
            raise ValueError("a KL-penalised reward needs ctx with 'pol' and 'ref'")
        ratio = env.logprob(ctx["pol"], task, seq) - env.logprob(ctx["ref"], task, seq)
        return inner(env, seq, task, ctx) - beta * ratio

    reward.__name__ = "%s_kl%g" % (getattr(inner, "__name__", "reward"), beta)
    reward.__doc__ = "%s minus %g * log-ratio to the reference policy." % (reward.__name__, beta)
    return reward


def needs_context(spec):
    """True if `get(spec)` returns a reward that reads `ctx`. Used to skip building one."""
    return "+kl" in spec


def get(spec):
    """Resolve a reward spec: `<name>` or `<name>+kl<beta>`, e.g. `keyword+kl0.25`."""
    name, _, tail = spec.partition("+kl")
    try:
        fn = REWARDS[name]
    except KeyError:
        raise SystemExit("unknown reward %r; known: %s" % (name, ", ".join(sorted(REWARDS))))
    if not tail:
        return fn
    try:
        beta = float(tail)
    except ValueError:
        raise SystemExit("bad KL coefficient in reward spec %r" % spec)
    return kl_penalised(fn, beta)
