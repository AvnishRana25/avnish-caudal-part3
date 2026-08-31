"""Stage one version of the task-review repository and run one test suite against it.

    PYTHONPATH=. python3 task3/run_suite.py --version before --suite bundle
    PYTHONPATH=. python3 task3/run_suite.py --version after  --suite replacement

This reproduces what ``task-review/run.sh`` intends to do -- copy ``<version>/pricing.py`` and a
``tests/`` directory into a scratch directory, then run the suite there with the scratch directory
on ``PYTHONPATH`` -- with two deviations forced by the environment, both recorded in the audit:

  1. ``run.sh`` calls bare ``mktemp -d``, which this sandbox refuses; staging goes under ``$TMPDIR``.
  2. pytest is not installed and PyPI is blocked, so ``task3/_exec_suite.py`` runs the suite.

``task-review/`` is read-only kit material, so it is never edited: this script is a parallel
runner, not a patch. Reports go to ``results/task3/raw/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "task-review"
SUITES = {
    "bundle": BUNDLE / "tests",
    "replacement": ROOT / "task3" / "replacement_tests",
}
VERSIONS = ("before", "after")


def stage_root():
    tmp = os.environ.get("TMPDIR") or ""
    if not tmp or not Path(tmp).is_dir():
        raise SystemExit("TMPDIR is unset or missing; this sandbox requires it for scratch space")
    return Path(tmp) / "kiro-task3-stage"


def stage(label, suite, impl_source):
    """Build a clean scratch copy: `impl_source` as pricing.py, tests/ from the chosen suite."""
    src_tests = SUITES[suite]
    if not src_tests.exists():
        raise SystemExit("missing input: %s" % src_tests)

    work = stage_root() / ("%s-%s" % (suite, label))
    # Guard the rmtree: only ever inside our own prefix under TMPDIR.
    assert work.parent.name == "kiro-task3-stage" and work.parent.parent == Path(os.environ["TMPDIR"]), work
    if work.exists():
        shutil.rmtree(work)
    (work / "tests").mkdir(parents=True)
    (work / "pricing.py").write_text(impl_source)
    for f in sorted(src_tests.glob("test_*.py")):
        shutil.copy2(f, work / "tests" / f.name)
    return work


def execute(label, suite, impl_source, json_path):
    """Run one suite against one implementation in a fresh staged copy. Returns (rc, stdout)."""
    work = stage(label, suite, impl_source)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(work)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, str(ROOT / "task3" / "_exec_suite.py"), "tests",
           "--json", str(json_path), "--suite", suite, "--version", label,
           "--scrub", "%s=<STAGE>" % work, "--scrub", "%s=<ROOT>" % ROOT]
    proc = subprocess.run(cmd, cwd=str(work), env=env, capture_output=True, text=True)
    shutil.rmtree(work)
    return proc.returncode, proc.stdout + (("\n" + proc.stderr) if proc.stderr.strip() else "")


def run(version, suite, quiet=False):
    impl = BUNDLE / version / "pricing.py"
    if not impl.exists():
        raise SystemExit("missing input: %s" % impl)
    out_dir = ROOT / "results" / "task3" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / ("%s-%s.json" % (suite, version))
    log_path = out_dir / ("%s-%s.txt" % (suite, version))

    rc, body = execute(version, suite, impl.read_text(), json_path)
    header = ("$ ./run.sh %s   [re-implemented: stage under $TMPDIR, runner task3/_exec_suite.py]\n"
              "suite=%s  version=%s  stage=<STAGE>  PYTHONPATH=<STAGE>\n" % (version, suite, version))
    log_path.write_text(header + body + "--- %s/%s: exit code %d ---\n" % (suite, version, rc))
    if not quiet:
        sys.stdout.write(header + body)
        print("--- %s/%s: exit code %d ---" % (suite, version, rc))
    return rc, json_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=VERSIONS + ("both",), default="both")
    ap.add_argument("--suite", choices=tuple(SUITES) + ("both",), default="both")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    versions = VERSIONS if args.version == "both" else (args.version,)
    suites = tuple(SUITES) if args.suite == "both" else (args.suite,)
    codes = {}
    for suite in suites:
        for version in versions:
            rc, path = run(version, suite, quiet=args.quiet)
            codes["%s/%s" % (suite, version)] = rc
    if len(codes) > 1:
        print("\nexit codes: %s" % json.dumps(codes, sort_keys=True))
    return 0  # a failing suite is data here, not a runner error


if __name__ == "__main__":
    raise SystemExit(main())
