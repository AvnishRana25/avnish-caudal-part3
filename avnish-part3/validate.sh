#!/bin/bash
# Clean-environment validation: build a fresh virtualenv, install the declared
# requirements into it, and reproduce all three tasks from that environment.
#
#   ./validate.sh              # core reproduction: retrains the 7 Task 1 arms
#   ./validate.sh --extended   # core, plus the 7-arm optimiser sweep of §8
#   ./validate.sh --quick      # no retraining: Task 1 tables rebuilt from saved CSVs
#   ./validate.sh --venv DIR   # where to build the environment (default $TMPDIR)
#
# The core run reproduces every headline Task 1 number from source: the untrained
# base rates, then all seven reward-hacking arms at five seeds, 600 steps, K=8,
# batch 8, both evaluations, the divergence table and the collapse check. The
# extended study (`task1-report.md` §8: seven learning-rate and normalisation
# configurations at three seeds) is separate. Without --extended its committed
# CSVs are read rather than regenerated, and the summary says so explicitly.
# Measured runtimes are in README.md, "Reproducing the results".
#
# Every step runs through the new environment's interpreter: $VENV/bin is put at
# the front of PATH, so the scripts that call bare `python3` -- including
# `task3/reproduce.sh` and the kit's own `task-review/run.sh` -- use it too.
#
# Exit 0 means every step that could run passed. Steps that cannot run on a
# machine without network access to PyPI are named in the summary rather than
# silently passed; see README.md, "Known limitations".
set -u
cd "$(dirname "$0")" || exit 2

QUICK=0
EXTENDED=0
VENV="${TMPDIR:-/tmp}/part3-validate-venv"
while [ $# -gt 0 ]; do
    case "$1" in
        --quick) QUICK=1 ;;
        --extended) EXTENDED=1 ;;
        --venv)  shift; VENV="${1:?--venv needs a directory}" ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
if [ "$QUICK" -eq 1 ] && [ "$EXTENDED" -eq 1 ]; then
    echo "--quick and --extended are mutually exclusive" >&2; exit 2
fi

STATUS=0
SKIPPED=""
STEP=0
export PYTHONPATH=.
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl"

step() {                       # step "title"
    STEP=$((STEP + 1))
    echo
    echo "================================================================"
    echo "  $STEP/8  $1"
    echo "================================================================"
}

run() {                        # run "label" cmd...
    local label="$1"; shift
    local start=$SECONDS
    if "$@"; then
        echo "  ok    $label  [$((SECONDS - start))s]"
    else
        echo "  FAIL  $label  [$((SECONDS - start))s]"
        STATUS=1
    fi
}

skip() {                       # skip "label" "reason"
    echo "  SKIP  $1 -- $2"
    SKIPPED="$SKIPPED
  - $1: $2"
}

# ---------------------------------------------------------------- 1. fresh venv
step "create a fresh virtual environment"
rm -rf "$VENV"
if ! python3 -m venv "$VENV"; then
    echo "  FAIL  python3 -m venv $VENV" >&2
    exit 1
fi
echo "  ok    $VENV ($("$VENV/bin/python3" --version))"

# ------------------------------------------------------------ 2. install deps
step "install requirements"
if "$VENV/bin/python3" -m pip install -q --disable-pip-version-check -r requirements.txt; then
    echo "  ok    pip install -r requirements.txt"
    "$VENV/bin/python3" -m pip list --format=freeze | grep -Ei '^(numpy|pytest|matplotlib)='
else
    echo "  pip install failed (no index reachable?) -- rebuilding with --system-site-packages"
    rm -rf "$VENV"
    python3 -m venv --system-site-packages "$VENV" || exit 1
    skip "pip install -r requirements.txt" "no reachable package index; using system site-packages"
    "$VENV/bin/python3" - <<'PY'
import importlib.util
missing = [m for m in ("numpy", "matplotlib", "pytest") if not importlib.util.find_spec(m)]
print("  declared dependencies present:", "all" if not missing else "all but %s" % missing)
PY
fi
export PATH="$VENV/bin:$PATH"
HAVE_PYTEST=0
python3 -c "import pytest" 2>/dev/null && HAVE_PYTEST=1

# --------------------------------------------------------- 3. documented cmds
step "run the documented commands"
run "python3 mock_model.py"                       python3 mock_model.py
run "python3 toy_env.py"                          python3 toy_env.py
run "frozen black-box manifest (7 files)"         shasum -a 256 -c results/task2/blackbox_frozen.sha256
for pair in "README.md results/task1 results/task2 results/task3 task-review" \
            "task1-report.md results/task1" \
            "memo.md results/task2" \
            "review.md results/task3 task-review task3/replacement_tests" \
            "AI-USAGE.md results/task1 results/task2 results/task3 task-review"; do
    # shellcheck disable=SC2086
    set -- $pair
    report="$1"; shift
    if python3 tools/trace_numbers.py "$report" "$@" > /dev/null; then
        echo "  ok    every number in $report traces to a saved value"
    else
        echo "  note  $report has flagged literals; tests/ checks them against the stated list"
        python3 tools/trace_numbers.py "$report" "$@" | tail -n +3 | sed 's/^/        /'
    fi
done

# ------------------------------------------------------------------ 4. tests
step "run all tests"
SUITES="task1/tests task2/tests task3/tests tests"
if [ "$HAVE_PYTEST" -eq 1 ]; then
    # shellcheck disable=SC2086
    run "pytest $SUITES (116 expected)" python3 -m pytest $SUITES -q
else
    skip "python3 -m pytest" "pytest is not installed in this sandbox"
    for suite in $SUITES; do
        run "pytest_fallback $suite" python3 tools/pytest_fallback.py "$suite"
    done
fi

# ------------------------------------------------------------- 5. reproduce T1
step "reproduce Task 1 (core)"
if [ "$QUICK" -eq 1 ]; then
    run "reward_hacking --tables-only"   python3 -m task1.reward_hacking --tables-only
    run "failure_analysis --tables-only" python3 -m task1.failure_analysis --tables-only
    skip "task1 retraining" "--quick given; tables rebuilt from the saved curves instead"
else
    run "reward_hacking --seeds 0,1,2,3,4" python3 -m task1.reward_hacking --seeds 0,1,2,3,4
    if [ "$EXTENDED" -eq 1 ]; then
        run "failure_analysis --seeds 0,1,2" python3 -m task1.failure_analysis --seeds 0,1,2
    else
        run "failure_analysis --tables-only" python3 -m task1.failure_analysis --tables-only
        skip "failure_analysis retraining" \
             "extended study; its tables were rebuilt from the committed curves_fa_*.csv, not retrained (--extended retrains them)"
    fi
fi

# ------------------------------------------------------------- 6. reproduce T2
step "reproduce Task 2"
# verify rebuilds the entire 8,975-trial grid into a temporary log and compares
# it with the committed one, so it reproduces the measurements without writing
# over the frozen artefacts.
run "task2.verify (18 claim rows, 5 checks)" python3 -m task2.verify
run "task2.analyse"                          bash -c 'python3 -m task2.analyse > /dev/null'
run "task2.postsource"                       bash -c 'python3 -m task2.postsource > /dev/null'
run "tools/sizing.py"                        bash -c 'python3 tools/sizing.py > /dev/null'

# ------------------------------------------------------------- 7. reproduce T3
step "reproduce Task 3"
run "task3/reproduce.sh" ./task3/reproduce.sh

# --------------------------------------------------------------- 8. outputs
step "verify outputs exist"
MISSING=""
for path in README.md AI-USAGE.md task1-report.md memo.md review.md requirements.txt \
            results/task1 results/task2 results/task3 \
            results/task1/hacking_table.csv results/task1/failure_analysis.csv \
            results/task2/probe_log.jsonl results/task2/findings.csv \
            results/task3/mutation_matrix.json results/task3/raw/bundle-after.json; do
    [ -e "$path" ] || MISSING="$MISSING $path"
done
if [ -n "$MISSING" ]; then
    echo "  FAIL  missing outputs:$MISSING"
    STATUS=1
else
    echo "  ok    every required deliverable and results tree is present"
fi
echo "  results/task1: $(find results/task1 -type f | wc -l | tr -d ' ') files"
echo "  results/task2: $(find results/task2 -type f | wc -l | tr -d ' ') files"
echo "  results/task3: $(find results/task3 -type f | wc -l | tr -d ' ') files"
run "task3 artefact manifest (10 files)" shasum -a 256 -c results/task3/artefacts.sha256
run "frozen manifest, after all reruns" shasum -a 256 -c results/task2/blackbox_frozen.sha256

# ----------------------------------------------------------------- summary
echo
echo "================================================================"
if [ "$QUICK" -eq 1 ]; then
    echo "  mode: --quick (no Task 1 retraining)"
elif [ "$EXTENDED" -eq 1 ]; then
    echo "  mode: --extended (core reproduction plus the §8 optimiser sweep)"
else
    echo "  mode: core reproduction (7 reward-hacking arms x 5 seeds x 600 steps)"
fi
if [ -n "$SKIPPED" ]; then
    echo "  steps substituted or skipped in this environment:$SKIPPED"
    echo "----------------------------------------------------------------"
fi
if [ "$STATUS" -eq 0 ]; then
    echo "  validate.sh: OK  (${SECONDS}s)"
else
    echo "  validate.sh: FAILED  (${SECONDS}s)"
fi
echo "================================================================"
exit $STATUS
