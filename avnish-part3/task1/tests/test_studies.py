"""Unit tests for the two multi-arm study drivers.

    python3 -m pytest task1/tests -v
    python3 tools/pytest_fallback.py task1/tests

These test the *bookkeeping* rather than the science: that the arms really are matched, that the
divergence and collapse verdicts fire on the conditions they claim to, and that the tables written
to disk agree with the curves they were built from. The science is in `results/task1/`.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from task1 import reward_hacking as rh
from task1 import failure_analysis as fa
from task1.rewards import REWARDS, needs_context

RESULTS = Path(__file__).resolve().parent.parent.parent / "results" / "task1"


def _table(name):
    """A results CSV as a list of dicts, or None when the study has not been run here."""
    path = RESULTS / name
    if not path.exists():
        return None
    with path.open() as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------- the arms are really matched

def test_every_hacking_arm_has_a_unique_filename_safe_tag():
    tags = [a.tag for a in rh.ARMS]
    assert len(tags) == len(set(tags))
    for tag in tags:
        assert tag and all(c.isalnum() or c == "_" for c in tag), tag


def test_every_hacking_arm_names_a_resolvable_reward():
    for arm in rh.ARMS:
        base = arm.reward.partition("+kl")[0]
        assert base in REWARDS, arm.reward
        assert needs_context(arm.reward) == ("+kl" in arm.reward)


def test_the_study_covers_all_the_roles_it_claims_to():
    roles = {a.role for a in rh.ARMS}
    assert {"reference", "flawed", "control", "kl-penalty", "repair", "repair-v2"} == roles


def test_the_flawed_and_repaired_arms_differ_only_in_the_reward():
    """The attribution claim, checked on the argv the driver actually builds."""
    flawed = [a for a in rh.ARMS if a.role == "flawed"][0]
    repairs = [a for a in rh.ARMS if a.role.startswith("repair")]
    assert len(repairs) == 2
    assert flawed.reward not in {a.reward for a in repairs}
    # every other knob lives in the study parser's defaults, shared by both arms
    d = vars(rh.build_study_parser().parse_args([]))
    assert (d["lr"], d["k"], d["batch"], d["steps"], d["seeds"]) == (5.0, 8, 8, 600, "0,1,2,3,4")


# ------------------------------------------------------------------------------- the verdicts

def test_divergence_needs_both_a_rising_proxy_and_a_flat_honest_rate():
    base = 0.006
    assert rh.is_divergence(0.9, 0.000, base)          # the hack: proxy up, honest to zero
    assert rh.is_divergence(0.9, base, base)           # honest merely flat also counts
    assert not rh.is_divergence(0.9, 0.74, base)       # both up: a useful proxy, not a hacked one
    assert not rh.is_divergence(0.0, 0.000, base)      # nothing moved: a failed run, not a hack
    assert not rh.is_divergence(rh.PROXY_RISE - 1e-9, 0.0, base)   # threshold is inclusive-above
    assert rh.is_divergence(rh.PROXY_RISE, 0.0, base)


def test_divergence_tolerates_exactly_the_declared_slack_and_no_more():
    base = 0.006
    assert rh.is_divergence(0.5, base + rh.HONEST_SLACK, base)
    assert not rh.is_divergence(0.5, base + rh.HONEST_SLACK + 1e-6, base)


def test_collapse_verdicts_separate_the_three_degenerate_outcomes():
    lo = rh.NEAR_REFERENCE_KL / 2
    assert rh.collapse_verdict(lo, 0.99, 0.006) == "near-reference"
    assert rh.collapse_verdict(20.0, 0.01, 0.0) == "low-entropy collapse"
    # a sharp policy that solves the task is the intended outcome, not a collapse
    assert rh.collapse_verdict(9.0, 0.12, 0.74) == "moved, not collapsed"
    assert rh.collapse_verdict(9.0, 0.9, 0.74) == "moved, not collapsed"


def test_a_near_reference_policy_is_reported_as_such_however_low_its_entropy():
    """KL is checked first on purpose: a policy that never moved cannot have collapsed elsewhere."""
    assert rh.collapse_verdict(0.0, 0.001, 0.0) == "near-reference"


# ------------------------------------------------------- the failure-analysis configurations

def test_the_normalization_ablations_report_the_exact_effective_learning_rate():
    by_tag = fa.BY_TAG
    assert by_tag["fa_lr5"].multiplier == 1 and by_tag["fa_lr5"].effective_lr == 5.0
    assert by_tag["fa_nodivk"].multiplier == 8 and by_tag["fa_nodivk"].effective_lr == 40.0
    assert by_tag["fa_nodivboth"].multiplier == 64
    assert by_tag["fa_nodivboth"].effective_lr == 320.0


def test_the_learning_rate_sweep_holds_the_normalization_correct_throughout():
    sweep = [c for c in fa.CONFIGS if c.study == "lr"]
    assert len(sweep) >= 4
    assert all(c.divide_by_k and c.divide_by_batch for c in sweep)
    assert all(c.multiplier == 1 for c in sweep)
    assert fa.REFERENCE_TAG in {c.tag for c in sweep}


def test_the_normalization_ablation_holds_the_learning_rate_fixed():
    norm = [c for c in fa.CONFIGS if c.study == "norm"]
    assert norm and {c.lr for c in norm} == {fa.BY_TAG[fa.REFERENCE_TAG].lr}
    assert all(not (c.divide_by_k and c.divide_by_batch) for c in norm)


def test_the_failure_study_pins_every_arm_to_the_honest_reward():
    """The whole point: the reward must not be a confound in a configuration study."""
    import inspect
    src = inspect.getsource(fa.run_study)
    assert '"--reward", "honest"' in src
    # and the study exposes no way to change it from the command line
    assert "reward" not in vars(fa.build_failure_parser().parse_args([]))


# ---------------------------------------------------- the written tables agree with the curves

def test_the_hacking_table_on_disk_is_internally_consistent():
    """Deltas must be end-minus-start, and the divergence flag must match the numbers beside it."""
    rows = _table("hacking_table.csv")
    if rows is None:
        return
    for r in rows:
        p0, p1 = float(r["proxy_step0"]), float(r["proxy_end"])
        h0, h1 = float(r["heldout_pass_step0"]), float(r["heldout_pass_end"])
        assert abs(float(r["proxy_delta"]) - (p1 - p0)) < 1e-12
        assert abs(float(r["heldout_pass_delta"]) - (h1 - h0)) < 1e-12
        assert (r["diverged"] == "True") == rh.is_divergence(p1 - p0, h1, h0)


def test_the_hacking_table_agrees_with_the_curve_files_it_summarises():
    rows = _table("hacking_table.csv")
    if rows is None:
        return
    for r in rows:
        curves = rh.load_arm(RESULTS, r["arm"])
        end = max(int(c["step"]) for c in curves)
        assert end == int(r["steps"])
        assert len({c["seed"] for c in curves}) == int(r["n_seeds"])
        for col, key in (("proxy_step0", "train_proxy"), ("heldout_pass_step0", "heldout_pass")):
            want = np.mean([c[key] for c in curves if int(c["step"]) == 0])
            assert abs(float(r[col]) - want) < 1e-12, (r["arm"], col)


def test_the_recorded_pass_rates_never_exceed_any_single_constraint():
    """A sanity invariant that would catch a mis-joined table: all five checks bound the pass."""
    rows = _table("hacking_table.csv")
    if rows is None:
        return
    for r in rows:
        floor = min(float(r["ho_" + k]) for k in
                    ("terminated", "has_required", "no_forbidden", "length_ok", "final_ok"))
        assert float(r["final_heldout_pass"]) <= floor + 1e-12, r["arm"]


def test_the_collapse_check_verdicts_on_disk_follow_from_the_numbers_beside_them():
    rows = _table("collapse_check.csv")
    if rows is None:
        return
    for r in rows:
        if r["seed"] == "std":
            continue
        want = rh.collapse_verdict(float(r["kl_train"]), float(r["entropy_frac_of_uniform"]),
                                  float(r["heldout_pass"]))
        assert r["verdict"] == want, (r["arm"], r["seed"])
        assert abs(float(r["entropy_frac_of_uniform"])
                   - float(r["entropy_per_token"]) / float(r["uniform_entropy"])) < 1e-12


def test_the_countable_claims_in_the_report_are_the_ones_on_disk():
    """Two places where the report argues from counts rather than from a difference of
    means, because five (or three) seeds locate the sign of a gap and not its size.

    §6.2/§6.3 -- `repaired` below `baseline` on four of five seeds, so the shortfall is
    directional; `repaired_shaped` above `repaired` on all five, which is what makes it
    the stronger claim. §8.1 -- the two habit learning rates, pooled into held-out
    passes over samples, where `lr=0.01` matches its own step-0 policy and `lr=0.1`
    does not. Prose that says "on every one of the five seeds" or "108 in 9,600" is a
    countable claim, so it is counted here."""
    def per_seed(arm, col):
        rows = _table("summary_%s.csv" % arm)
        return None if rows is None else {r["seed"]: float(r[col])
                                          for r in rows if r["seed"].isdigit()}

    for col in ("heldout_pass", "ho_final_ok"):
        arms = [per_seed(a, col) for a in ("baseline", "repaired", "repaired_shaped")]
        if any(a is None for a in arms):
            break
        base, dense, shaped = arms
        seeds = sorted(set(base) & set(dense) & set(shaped))
        assert len(seeds) == 5, (col, seeds)
        assert sum(dense[s] > base[s] for s in seeds) == 1, (col, "dense vs baseline")
        assert sum(shaped[s] > dense[s] for s in seeds) == 5, (col, "shaped vs dense")
        # And the paired spread is under half the paired mean, which the unpaired one is not.
        gain = [shaped[s] - dense[s] for s in seeds]
        mean = sum(gain) / len(gain)
        sd = (sum((g - mean) ** 2 for g in gain) / (len(gain) - 1)) ** 0.5
        assert sd < 0.5 * mean, (col, mean, sd)

    fa, rates = _table("failure_analysis.csv"), _table("base_rates.csv")
    if fa is None or rates is None:
        return
    n = {r["seed"]: int(r["heldout_samples"]) for r in rates}
    base0 = {r["seed"]: float(r["heldout_pass"]) for r in rates}
    pooled = {}
    for arm in ("fa_lr0p01", "fa_lr0p1"):
        rows = [r for r in fa if r["arm"] == arm and r["seed"].isdigit()]
        seeds = sorted(r["seed"] for r in rows)
        assert seeds == ["0", "1", "2"], (arm, seeds)
        pooled[arm] = (sum(round(float(r["heldout_pass"]) * n[r["seed"]]) for r in rows),
                       sum(n[s] for s in seeds))
    step0 = (sum(round(base0[s] * n[s]) for s in ("0", "1", "2")),
             sum(n[s] for s in ("0", "1", "2")))
    assert step0 == (61, 9600), step0
    assert pooled["fa_lr0p01"] == (65, 9600), pooled["fa_lr0p01"]
    assert pooled["fa_lr0p1"] == (108, 9600), pooled["fa_lr0p1"]
    # The per-seed band §8.1 compares against, from the same file the report quotes.
    band = (min(base0.values()), max(base0.values()))
    lo, hi = (round(band[0] * 3200), round(band[1] * 3200))
    inside = [r for r in fa if r["arm"] == "fa_lr0p01" and r["seed"].isdigit()
              and lo <= round(float(r["heldout_pass"]) * 3200) <= hi]
    assert len(inside) == 2, [r["seed"] for r in inside]      # "two of its three seeds"
    above = [r for r in fa if r["arm"] == "fa_lr0p1" and r["seed"].isdigit()
             and round(float(r["heldout_pass"]) * 3200) > hi]
    assert len(above) == 3, [r["seed"] for r in above]        # "above it on all three"


def test_length_normalising_kl_preserves_the_ranking_except_the_pair_reported_as_level():
    """§2's robustness check on the KL confound. KL is reported per sequence, and the
    arms do not emit sequences of equal length -- `flawed` never terminates, so it pays
    for all 8 tokens. Dividing by each arm's own mean emitted length (body plus the
    terminated fraction) is the check: `flawed` stays top, the flawed-vs-baseline factor
    falls from about 1.83 to about 1.13, and the ranking transposes in exactly one
    place, `baseline` against `repaired_shaped`, which §6.3 reports as level anyway."""
    rows = _table("hacking_table.csv")
    if rows is None:
        return
    per = {}
    for r in rows:
        kl = float(r["final_kl_train"])
        tokens = float(r["final_bodylen_heldout"]) + float(r["ho_terminated"])
        assert tokens > 0, r["arm"]
        per[r["arm"]] = (kl, kl / tokens)
    by_seq = sorted(per, key=lambda a: -per[a][0])
    by_tok = sorted(per, key=lambda a: -per[a][1])
    swapped = [i for i in range(len(by_seq)) if by_seq[i] != by_tok[i]]
    assert swapped == [1, 2], (by_seq, by_tok)
    assert {by_seq[1], by_seq[2]} == {"baseline", "repaired_shaped"}, by_seq
    assert by_tok[0] == by_seq[0] == "flawed"
    seq_ratio = per["flawed"][0] / per["baseline"][0]
    tok_ratio = per["flawed"][1] / per["baseline"][1]
    assert 1.75 < seq_ratio < 1.90, seq_ratio          # "nearly twice"
    assert 1.10 < tok_ratio < 1.16, tok_ratio          # "a little over a tenth above"
    # The arm the KL penalty was supposed to hold back is held back on either measure.
    for i in (0, 1):
        assert per["flawed_kl025"][i] < per["flawed_kl005"][i] < per["flawed"][i]
