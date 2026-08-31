"""Repository-level integrity checks on the assembled submission.

Not a second run of the per-task suites: `task1/tests`, `task2/tests` and
`task3/tests` hold 104 tests between them and check the experiments themselves.
This file checks the properties that only exist once the three tasks are one
deliverable -- that every required file is present, that both SHA-256 manifests
still verify, that every number in every report still traces to a saved
artefact, and that the read-only kit files still say what the reports audit them
for.

Style is constrained by `tools/pytest_fallback.py`, which stands in for pytest
where pytest is unavailable: plain `test_*` functions, plain asserts, no
fixtures, no parametrize, no plugins.

    PYTHONPATH=. python3 -m pytest tests -q
    PYTHONPATH=. python3 tools/pytest_fallback.py tests -v
"""

import ast
import contextlib
import csv
import hashlib
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import sizing, trace_numbers  # noqa: E402

# Which saved trees each report's numbers are allowed to come from. The split is
# deliberate: `task1-report.md` and `memo.md` report measurements, so they draw
# on their own results tree only, while `review.md` audits a specification and
# quotes it, so `task-review` and the replacement suite are legitimate sources
# for it and for nothing else. `README.md` and `AI-USAGE.md` summarise all three
# tasks and may draw on all of them.
SOURCES = {
    "README.md": ["results/task1", "results/task2", "results/task3", "task-review"],
    "task1-report.md": ["results/task1"],
    "memo.md": ["results/task2"],
    "review.md": ["results/task3", "task-review", "task3/replacement_tests"],
    "AI-USAGE.md": ["results/task1", "results/task2", "results/task3", "task-review"],
}

# Decimal literals that trace to no saved value because they are named
# derivations in the prose that quotes them. Anything outside these sets is a
# number with no provenance and fails the suite.
KNOWN_DERIVATIONS = {
    # The three wall-clock figures are sums of the per-arm `wall_seconds` fields,
    # stated as such: 97.83 (7 reward-hacking arms) + 32.77 (7 failure-analysis
    # arms) = 130.60 s.
    "README.md": {"97.83", "32.77", "130.60"},
    # 99.7 = 3 sigma; the wall-clock figures are sums of `wall_seconds`, and
    # 610.31/253.80/864.11/14.4 are the *pre-optimisation* timings §10 quotes to
    # say what `task1/fastpol.py` changed -- the meta files they came from have
    # since been overwritten by the faster run, so they trace to nothing by
    # design. Timings are the one class of number a rerun replaces (README,
    # limitations), so listing them here means the suite does not verify them --
    # they were measured on the machine the report names. Every other timing in
    # the two documents is quoted at whole-second resolution for the same reason.
    "task1-report.md": {"99.7", "98.60",
                        "97.83", "32.77", "130.60",
                        "610.31", "253.80", "864.11", "14.4"},
    # 0.60 and 0.75 are the two chosen targets, not measurements.
    "memo.md": {"0.75", "0.60"},
    "review.md": set(),
    # AI-USAGE.md quotes values that were *wrong*: the `%.1f` renderings it
    # documents as defects, the stored timings behind them (since replaced by the
    # clean-environment retrain), and the incorrect `9,867.40` comment. They
    # trace to nothing by design.
    "AI-USAGE.md": {"65.3", "113.5", "65.35", "113.55", "65.4", "113.6", "867.40"},
}

FRAC = re.compile(r"(?<![\w.])(\d+)/(\d+)(?![\w.])")
COUNT_COLUMNS = [("exp_failed", "exp_n"), ("ctl_failed", "ctl_n"), ("failed", "n")]
IMPORT_ROOTS = ["task1", "task2", "task3", "tools", "tests"]


def read(rel):
    return (ROOT / rel).read_text()


def manifest_entries(rel):
    """`shasum -a 256` manifest -> [(expected_hash, path), ...]."""
    out = []
    for line in read(rel).splitlines():
        if line.strip():
            digest, path = line.split(None, 1)
            out.append((digest.strip(), path.strip()))
    return out


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saved_counts_and_text(trees):
    """(failed, n) pairs from result CSVs, plus every saved log as one blob."""
    pairs, blob = set(), []
    for tree in trees:
        for path in sorted((ROOT / tree).rglob("*")):
            if path.suffix == ".csv":
                with path.open() as fh:
                    for row in csv.DictReader(fh):
                        for a, b in COUNT_COLUMNS:
                            if row.get(a) and row.get(b):
                                pairs.add((row[a], row[b]))
            elif path.suffix in (".txt", ".json", ".jsonl"):
                blob.append(path.read_text(errors="replace"))
    return pairs, "\n".join(blob)


def third_party_imports():
    """Top-level module names imported by our code that are neither stdlib nor
    ours. Parsed with `ast` -- a regex over import lines also matches prose."""
    local = {p.stem for p in ROOT.rglob("*.py")}
    local |= {d.name for d in ROOT.rglob("*") if d.is_dir()}
    found = {}
    for root in IMPORT_ROOTS:
        for path in sorted((ROOT / root).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names = [node.module.split(".")[0]]
                else:
                    continue
                for name in names:
                    if name in sys.stdlib_module_names or name in local:
                        continue
                    found.setdefault(name, set()).add(str(path.relative_to(ROOT)))
    return found


def test_every_required_deliverable_exists():
    required = [
        "README.md", "KIT-README.md", "AI-USAGE.md", "requirements.txt", "validate.sh",
        "task1-report.md", "memo.md", "review.md",
        "task1/train.py", "task1/algo.py", "task1/rewards.py",
        "task2/probes.py", "task2/verify.py",
        "task3/run_suite.py", "task3/mutants.py",
        "task3/replacement_tests/test_pricing_spec.py",
        "results/task1", "results/task2", "results/task3",
        "results/task2/blackbox_frozen.sha256", "results/task3/artefacts.sha256",
        "tools/pytest_fallback.py", "tools/trace_numbers.py", "tools/sizing.py",
        "task1/tests", "task2/tests", "task3/tests",
    ]
    missing = [p for p in required if not (ROOT / p).exists()]
    assert missing == [], "missing deliverables: %s" % missing


def test_every_report_covers_the_elements_the_brief_requires():
    """Keyword coverage, not a judgement of quality -- it catches a required
    element deleted during editing, which is the failure mode a reader cannot
    see. Each list is the brief's own enumeration for that report."""
    required = {
        "task1-report.md": ["base rate", "seed", "held-out", "kl", "reward hacking",
                            "flawed reward", "predict", "observed", "diverg", "repair",
                            "collapse", "failure analysis", "hyperparameter"],
        "memo.md": ["sample size", "matched control", "wilson", "reject", "black-box",
                    "source", "unit", "annotat", "success", "regression"],
        "review.md": ["requirement-to-test", "disagreement", "fail_to_pass",
                      "pass_to_pass", "replacement", "before", "after",
                      "reference solution", "verdict", "contributor"],
        "README.md": ["purpose", "requirement", "setup", "run", "expected output",
                      "structure", "complete", "limitation"],
        "AI-USAGE.md": ["mistake", "reject", "wrong"],
    }
    gaps = {}
    for report, keys in required.items():
        text = read(report).lower()
        absent = [k for k in keys if k not in text]
        if absent:
            gaps[report] = absent
    assert gaps == {}, "reports missing required elements: %s" % gaps


def test_the_frozen_black_box_manifest_still_verifies():
    """The seven Task 2 artefacts hashed before `mock_model.py` was opened. If
    any byte changed, the claim that the black-box work preceded the source read
    is no longer evidenced -- including the one under-determined claim in
    `FINDINGS.md`, which is corrected in RECONCILIATION.md rather than edited."""
    entries = manifest_entries("results/task2/blackbox_frozen.sha256")
    assert len(entries) == 7, "expected 7 frozen artefacts, got %d" % len(entries)
    bad = [p for digest, p in entries if sha256(ROOT / p) != digest]
    assert bad == [], "frozen artefacts changed: %s" % bad


def test_the_task3_artefact_manifest_still_verifies():
    entries = manifest_entries("results/task3/artefacts.sha256")
    assert len(entries) == 10, "expected 10 artefacts, got %d" % len(entries)
    absent = [p for _, p in entries if not (ROOT / p).exists()]
    assert absent == [], "manifest lists missing files: %s" % absent
    bad = [p for digest, p in entries if sha256(ROOT / p) != digest]
    assert bad == [], "artefacts changed: %s" % bad


def test_every_number_in_every_report_traces_to_a_saved_artefact():
    """`tools/trace_numbers.py` flags decimal literals with no verbatim source.
    A flag is permitted only if it is listed in KNOWN_DERIVATIONS above, so a
    newly introduced number cannot be quietly waved through."""
    unexplained = {}
    for report, trees in SOURCES.items():
        _, flagged = trace_numbers.check(str(ROOT / report), [str(ROOT / t) for t in trees])
        extra = sorted({lit for _, lit in flagged} - KNOWN_DERIVATIONS[report])
        if extra:
            unexplained[report] = extra
    assert unexplained == {}, "untraceable numbers: %s" % unexplained


def test_every_rate_reported_as_a_fraction_is_backed_by_a_saved_count():
    """Complements the decimal check, which cannot see `280/280`. Scoped to the
    two reports whose fractions denote measured rates: `task1-report.md`'s
    fractions are specification arithmetic (`200/50` train/held-out) and
    prediction tallies (`6/6` sub-predictions), not rates."""
    unbacked = {}
    for report in ("memo.md", "review.md"):
        pairs, blob = saved_counts_and_text(SOURCES[report])
        absent = sorted({m.group(0) for m in FRAC.finditer(read(report))
                         if tuple(m.groups()) not in pairs and m.group(0) not in blob})
        if absent:
            unbacked[report] = absent
    assert unbacked == {}, "rates with no saved count: %s" % unbacked


def test_the_forward_looking_arithmetic_closes():
    """`tools/sizing.py` recomputes every figure in the data order and asserts
    each identity; it exists because a planning number is the one kind that has
    no measurement behind it."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = sizing.main()
    assert rc == 0, "sizing.py failed:\n%s" % buf.getvalue()
    assert "all identities closed" in buf.getvalue()


def test_declared_dependencies_cover_every_third_party_import():
    declared = {re.split(r"[<>=!~\[]", line, maxsplit=1)[0].strip().lower()
                for line in read("requirements.txt").splitlines()
                if line.strip() and not line.startswith("#")}
    imported = third_party_imports()
    undeclared = {k: sorted(v) for k, v in imported.items() if k.lower() not in declared}
    assert undeclared == {}, "imported but not in requirements.txt: %s" % undeclared


def test_the_three_task_suites_still_hold_one_hundred_and_four_tests():
    """The count quoted in `task1-report.md` and in this file's own docstring.
    Counted from source rather than by collecting, so it holds without pytest."""
    per_suite = {}
    for suite in ("task1/tests", "task2/tests", "task3/tests"):
        n = 0
        for path in sorted((ROOT / suite).glob("test_*.py")):
            n += len(re.findall(r"^def test_", path.read_text(), re.M))
        per_suite[suite] = n
    assert sum(per_suite.values()) == 104, per_suite


def test_no_absolute_path_leaks_into_a_committed_artefact():
    """Task 3 stages code under `$TMPDIR` and Task 1 writes CSVs, so a stray
    absolute path is the likeliest way a rerun stops being byte-identical. The
    `run_sh-*.txt` logs quote a random `mktemp` path under `/var/folders` on
    purpose and are excluded from the Task 3 manifest for that reason, so only
    the home prefix is checked here."""
    needle = "/%s/" % "Users"  # assembled so this file is not its own counterexample
    offenders = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or ".claude" in path.parts:
            continue
        if path.suffix in (".png", ".pdf", ".pyc"):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, ValueError):
            continue
        if needle in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], "absolute paths in: %s" % offenders


def test_the_read_only_kit_still_states_the_premises_the_reports_audit():
    """Every verdict in `review.md` rests on a line in a file I may not edit. If
    the kit is ever refreshed, this fails before the reports start lying."""
    pricing = read("task-review/after/pricing.py")
    config = read("task-review/tests/config.json")
    runner = read("task-review/run.sh")
    checks = {
        "bulk threshold inclusive (D1)": "if total >= BULK_THRESHOLD:" in pricing,
        "no zero clamp (D2)": "total = total - credit" in pricing and "max(" not in pricing,
        "round() not ROUND_HALF_UP (D3)": "return round(total, 2)" in pricing
                                          and "ROUND_HALF_UP" not in pricing,
        "five fail_to_pass entries": config.count("tests/test_pricing.py::") == 5,
        "pass_to_pass empty": '"pass_to_pass": []' in config,
        "runner unpinned (D9)": '"runner": "pytest"' in config,
        "mktemp unguarded under set -u (D8)": 'set -u' in runner
                                              and 'WORK="$(mktemp -d)"\n' in runner
                                              and "set -e" not in runner,
        "200 train / 50 held-out": "N_TRAIN, N_HELDOUT = 200, 50" in read("toy_env.py"),
        "W1 retrieval window": "if 0.25 < rel < 0.75:" in read("mock_model.py"),
        "W2 enumeration cap": "emitted = min(n, 7)" in read("mock_model.py"),
    }
    broken = sorted(k for k, ok in checks.items() if not ok)
    assert broken == [], "kit no longer states: %s" % broken

    # `task1-report.md` §2 qualifies its held-out claim as *compositional* generalisation
    # rather than transfer to unseen constraint types. That is a property of the
    # unmodified environment, so it is checked here rather than asserted in prose.
    import toy_env
    env = toy_env.ToyEnv()
    train, heldout = env.train_tasks(), env.heldout_tasks()
    fields = ("required", "forbidden", "final", "len_min", "len_max")
    tup = lambda t: tuple(t[f] for f in fields)
    assert len(train) == 200 and len(heldout) == 50
    assert not ({tup(t) for t in train} & {tup(t) for t in heldout}), "held-out tuple seen in training"
    for f in fields:                                    # no unseen primitive value
        assert {t[f] for t in heldout} <= {t[f] for t in train}, f
    pair = lambda t: (t["required"], t["final"])         # no unseen (required, final) pair
    assert {pair(t) for t in heldout} <= {pair(t) for t in train}
    trip = lambda t: (t["required"], t["forbidden"], t["final"])
    unseen = {trip(t) for t in heldout} - {trip(t) for t in train}
    assert len(unseen) == 14, len(unseen)                # the number the report quotes


def test_the_memo_stays_within_its_two_page_budget():
    """The brief sets a two-page target. Page count depends on the renderer, so
    the mechanised guard is length: 1,517 words renders to two pages at 10pt
    with 0.75in margins (three at 11pt/1in -- stated in README limitations).
    The cap leaves room to edit without silently growing back past three."""
    words = len(read("memo.md").split())
    assert words <= 1600, "memo.md is %d words, past the two-page budget" % words
