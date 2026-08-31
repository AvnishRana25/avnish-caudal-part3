"""Execute a pytest-style suite without pytest, from inside a staged repository.

Invoked by ``task3/run_suite.py`` inside the staging directory, not directly:

    cd <stage> && PYTHONPATH=<stage> python3 <root>/task3/_exec_suite.py tests --json out.json

``task-review/tests/config.json`` names ``pytest`` as its runner and the graded harness would use
it. pytest is not installed here and PyPI is blocked, so this module supplies the small part of
the pytest surface the two suites touch (``import pytest``, ``pytest.raises``) and reports results
under pytest's own node-id form, so they can be joined against ``config.json`` by name. If real
pytest *is* importable it is used instead of the shim and the report records which one ran.

Output is deliberately free of wall-clock times and absolute paths so that two runs of the same
suite against the same repository produce byte-identical JSON.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import traceback
from pathlib import Path


class _Raises:
    """``pytest.raises`` with the semantics the replacement suite relies on."""

    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match
        self.value = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError("DID NOT RAISE %r" % (self.expected,))
        if not issubclass(exc_type, self.expected):
            return False  # propagate: the wrong exception is a failure, not a pass
        if self.match is not None and not re.search(self.match, str(exc)):
            raise AssertionError(
                "raised %s(%r) which does not match %r" % (exc_type.__name__, str(exc), self.match)
            )
        self.value = exc
        return True


def _build_shim():
    import types

    mod = types.ModuleType("pytest")
    mod.raises = _Raises

    def fail(msg="", pytrace=True):
        raise AssertionError(msg)

    mod.fail = fail

    def skip(reason=""):
        raise _Skipped(reason)

    mod.skip = skip
    mod.__kiro_shim__ = True
    return mod


class _Skipped(Exception):
    pass


def install_pytest():
    """Return ("pytest-real"|"pytest-shim") after making `import pytest` work."""
    try:
        import pytest  # noqa: F401
    except ImportError:
        sys.modules["pytest"] = _build_shim()
        return "pytest-shim"
    return "pytest-real"


def collect_files(target):
    p = Path(target)
    if p.is_dir():
        return sorted(p.rglob("test_*.py"))
    if p.is_file():
        return [p]
    raise SystemExit("no such test path: %s" % target)


def load_module(path):
    name = "suite_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tests_in(mod):
    """pytest collects in definition order, not alphabetical order; mirror that."""
    found = []
    for name, obj in vars(mod).items():
        if name.startswith("test_") and callable(obj) and getattr(obj, "__module__", "") == mod.__name__:
            found.append((getattr(obj, "__code__", None) and obj.__code__.co_firstlineno or 0, name, obj))
    found.sort()
    return [(name, fn) for _, name, fn in found]


def scrub(text, substitutions):
    for needle, label in substitutions:
        if needle:
            text = text.replace(needle, label)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", help="test file or directory, relative to the staged repository")
    ap.add_argument("--json", required=True, help="absolute path for the machine-readable report")
    ap.add_argument("--suite", default="", help="label recorded in the report")
    ap.add_argument("--version", default="", help="before|after, recorded in the report")
    ap.add_argument("--scrub", action="append", default=[],
                    help="PATH=LABEL pairs removed from tracebacks so reports are reproducible")
    args = ap.parse_args(argv)

    subs = []
    for pair in args.scrub:
        needle, _, label = pair.partition("=")
        subs.append((needle, label))
    subs.sort(key=lambda s: -len(s[0]))  # longest path first, so /a/b is not eaten by /a

    runner = install_pytest()
    records = []
    for path in collect_files(args.target):
        rel = path.as_posix()
        try:
            mod = load_module(path)
        except Exception:
            records.append({
                "nodeid": rel,
                "outcome": "collection-error",
                "error_type": sys.exc_info()[0].__name__,
                "error_message": scrub(str(sys.exc_info()[1]), subs),
                "traceback": scrub(traceback.format_exc(), subs).rstrip().split("\n"),
            })
            continue
        for name, fn in tests_in(mod):
            rec = {"nodeid": "%s::%s" % (rel, name), "outcome": "passed",
                   "error_type": None, "error_message": None, "traceback": []}
            try:
                fn()
            except _Skipped as exc:
                rec.update(outcome="skipped", error_message=str(exc))
            except AssertionError as exc:
                rec.update(outcome="failed", error_type="AssertionError",
                           error_message=scrub(str(exc), subs),
                           traceback=scrub(traceback.format_exc(), subs).rstrip().split("\n"))
            except Exception as exc:
                rec.update(outcome="error", error_type=type(exc).__name__,
                           error_message=scrub(str(exc), subs),
                           traceback=scrub(traceback.format_exc(), subs).rstrip().split("\n"))
            records.append(rec)

    tally = {k: sum(1 for r in records if r["outcome"] == k)
             for k in ("passed", "failed", "error", "skipped", "collection-error")}
    report = {"suite": args.suite, "version": args.version, "runner": runner,
              "tally": tally, "tests": records}
    Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    for r in records:
        symbol = {"passed": "PASS", "failed": "FAIL", "error": "ERROR",
                  "skipped": "SKIP", "collection-error": "COLLECT-ERROR"}[r["outcome"]]
        print("%-13s %s" % (symbol, r["nodeid"]))
        if r["error_message"] and r["outcome"] != "passed":
            print("              %s" % r["error_message"].replace("\n", "\n              "))
    print("-- %s/%s: %d passed, %d failed, %d error, %d skipped (runner=%s)"
          % (args.version, args.suite, tally["passed"], tally["failed"], tally["error"],
             tally["skipped"], runner))
    bad = tally["failed"] + tally["error"] + tally["collection-error"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
