"""Negative controls for the Task 3 audit tooling.

    PYTHONPATH=. python3 tools/pytest_fallback.py task3/tests -v

The audit's conclusions rest on three pieces of my own machinery: the ``pytest`` shim in
``task3/_exec_suite.py``, the ``assert_total`` helper inside the replacement suite, and the
mutation tables in ``task3/mutants.py``. If any of those silently did nothing, the audit would
report clean results for the wrong reason. These tests make each of them fail on demand.
"""

import importlib.util
import sys
import types
from decimal import Decimal
from pathlib import Path

from task3 import _exec_suite, mutants

ROOT = Path(__file__).resolve().parent.parent.parent
SPEC_SUITE = ROOT / "task3" / "replacement_tests" / "test_pricing_spec.py"


def _load_replacement_suite():
    """Load the replacement suite against a stub `pricing`, to test its helpers directly."""
    stub = types.ModuleType("pricing")

    class UnknownTier(Exception):
        pass

    stub.UnknownTier = UnknownTier
    stub.apply_discount = lambda items, tier, credit=0: 0.0
    sys.modules["pricing"] = stub
    _exec_suite.install_pytest()
    spec = importlib.util.spec_from_file_location("spec_suite_under_test", SPEC_SUITE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_raises_shim_accepts_the_expected_exception():
    with _exec_suite._Raises(ValueError):
        raise ValueError("boom")


def test_raises_shim_fails_when_nothing_is_raised():
    try:
        with _exec_suite._Raises(ValueError):
            pass
    except AssertionError as exc:
        assert "DID NOT RAISE" in str(exc)
    else:
        raise AssertionError("the shim let a non-raising block pass")


def test_raises_shim_propagates_a_different_exception():
    try:
        with _exec_suite._Raises(ValueError):
            raise KeyError("wrong one")
    except KeyError:
        pass
    else:
        raise AssertionError("the shim swallowed an exception it was not asked for")


def test_raises_shim_enforces_the_match_pattern():
    try:
        with _exec_suite._Raises(ValueError, match="platinum"):
            raise ValueError("bronze")
    except AssertionError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("the shim ignored its match pattern")


def test_collection_preserves_definition_order():
    mod = types.ModuleType("ordered")
    exec("def test_zebra(): pass\ndef test_apple(): pass\ndef test_mango(): pass\n", vars(mod))
    for fn in vars(mod).values():  # exec() leaves __module__ unset for the caller's purposes
        if callable(fn):
            fn.__module__ = "ordered"
    mod.__name__ = "ordered"
    assert [n for n, _ in _exec_suite.tests_in(mod)] == ["test_zebra", "test_apple", "test_mango"]


def test_assert_total_accepts_an_equal_value_in_any_numeric_type():
    suite = _load_replacement_suite()
    for value in (0.13, Decimal("0.13"), Decimal("0.1300")):
        suite.assert_total(value, "0.13")
    suite.assert_total(100, "100.00")


def test_assert_total_rejects_a_one_cent_difference():
    suite = _load_replacement_suite()
    try:
        suite.assert_total(0.12, "0.13")
    except AssertionError as exc:
        assert "expected 0.13" in str(exc)
    else:
        raise AssertionError("assert_total accepted a value that was a cent out")


def test_assert_total_rejects_a_total_that_is_not_a_whole_number_of_cents():
    suite = _load_replacement_suite()
    try:
        suite.assert_total(89.991, "89.991")
    except AssertionError as exc:
        assert "whole number of cents" in str(exc)
    else:
        raise AssertionError("assert_total accepted an unrounded total")


def test_every_mutation_target_applies_exactly_once():
    reference = (ROOT / "task-review" / "after" / "pricing.py").read_text()
    bases = {"A": mutants.SPEC, "B": reference, "C": mutants.HARDCODED}
    tables = {"A": mutants.FAMILY_A, "B": mutants.FAMILY_B, "C": mutants.FAMILY_C}
    for family, table in tables.items():
        for spec in table:
            mutated = mutants.mutate(bases[family], spec["subs"])
            compile(mutated, spec["label"], "exec")  # a mutant that will not parse proves nothing
            if spec["subs"]:
                assert mutated != bases[family], "%s did not change the source" % spec["label"]
            else:
                assert mutated == bases[family], "%s is meant to be the family base" % spec["label"]


def test_mutate_rejects_a_target_that_is_absent():
    try:
        mutants.mutate("a = 1\n", [("b = 2", "b = 3")])
    except SystemExit as exc:
        assert "appears 0 times" in str(exc)
    else:
        raise AssertionError("mutate() accepted a substitution that could not apply")


def test_mutate_rejects_a_target_that_is_ambiguous():
    try:
        mutants.mutate("x = 1\nx = 1\n", [("x = 1", "x = 2")])
    except SystemExit as exc:
        assert "appears 2 times" in str(exc)
    else:
        raise AssertionError("mutate() accepted an ambiguous substitution")


def test_reward_criterion_is_read_from_config_json_not_restated():
    import json

    cfg = json.loads((ROOT / "task-review" / "tests" / "config.json").read_text())
    fail_to_pass, pass_to_pass = mutants.reward_criterion()
    assert fail_to_pass == cfg["fail_to_pass"]
    assert pass_to_pass == cfg["pass_to_pass"]


def test_family_a_base_satisfies_the_clauses_of_instruction_md():
    """The three clauses the reference gets wrong, checked directly against the Family A base."""
    ns = {}
    exec(compile(mutants.SPEC, "SPEC", "exec"), ns)
    apply_discount = ns["apply_discount"]
    one = lambda price: [{"price": price, "qty": 1}]  # noqa: E731
    assert apply_discount(one(10000.00), "bronze") == 10000.00     # requirement 2 boundary
    assert apply_discount(one(100.00), "bronze", credit=500) == 0.00  # requirement 3 clamp
    assert apply_discount(one(0.125), "bronze") == 0.13            # requirement 5 worked example
    try:
        apply_discount(one(100.00), "platinum")
    except ns["UnknownTier"]:
        pass
    else:
        raise AssertionError("the Family A base does not raise UnknownTier")
