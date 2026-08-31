"""A tiny stand-in for `pytest` for environments where it is not installed.

    python3 tools/pytest_fallback.py task1/tests
    python3 tools/pytest_fallback.py task1/tests -k normalization -v

pytest is the intended runner and `requirements.txt` asks for it; this exists only so the test
suite is runnable on a bare Python with numpy, which is the situation this work was done in
(the sandbox blocks PyPI). It collects `test_*` functions from `test_*.py`, calls them, and
reports. It deliberately supports no fixtures, no parametrization and no plugins: the tests are
written as plain functions with plain asserts so that both runners see identical behaviour.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def collect_files(targets):
    files = []
    for t in targets:
        p = Path(t)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("test_*.py")))
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit("no such path: %s" % t)
    return files


def load_module(path):
    name = "fallback_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def tests_in(mod):
    for name in sorted(vars(mod)):
        fn = vars(mod)[name]
        if name.startswith("test_") and callable(fn) and fn.__module__ == mod.__name__:
            yield name, fn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", default=["task1/tests"])
    ap.add_argument("-k", dest="pattern", default=None, help="substring filter on test names")
    ap.add_argument("-v", "--verbose", action="store_true", help="print each test as it runs")
    args = ap.parse_args(argv)

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))  # so `import task1.algo` and `import toy_env` resolve

    passed, failures, skipped = 0, [], 0
    t0 = time.perf_counter()
    for path in collect_files(args.targets or ["task1/tests"]):
        mod = load_module(path)
        for name, fn in tests_in(mod):
            if args.pattern and args.pattern not in name:
                skipped += 1
                continue
            label = "%s::%s" % (path.as_posix(), name)
            try:
                fn()
            except Exception:
                failures.append((label, traceback.format_exc()))
                print("FAIL %s" % label)
            else:
                passed += 1
                if args.verbose:
                    print("ok   %s" % label)
    wall = time.perf_counter() - t0

    for label, tb in failures:
        print("\n" + "=" * 78 + "\nFAILED %s\n%s" % (label, tb.rstrip()))
    print("\n%d passed, %d failed%s in %.2fs"
          % (passed, len(failures), (", %d deselected" % skipped) if skipped else "", wall))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
