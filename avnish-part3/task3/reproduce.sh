#!/bin/bash
# Rerun every Task 3 measurement from scratch and check the artefacts come back identical.
#
#   ./task3/reproduce.sh
#
# Step 1 records the bundle's own runner verbatim; it fails here for environment reasons that are
# themselves findings (see task3/DISAGREEMENTS.md, D8). Its log embeds a random mktemp path, so it
# is deliberately left out of the hash manifest. Everything else is byte-reproducible.
set -u
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=.
RAW=results/task3/raw
mkdir -p "$RAW"
STATUS=0

echo "== 1/5  the bundle's own runner, as shipped =="
for v in before after; do
    ./task-review/run.sh "$v" > "$RAW/run_sh-$v.txt" 2>&1
    echo "  ./task-review/run.sh $v -> exit $?  (log: $RAW/run_sh-$v.txt)"
done

echo "== 2/5  negative controls on the audit tooling =="
python3 tools/pytest_fallback.py task3/tests || STATUS=1

echo "== 3/5  both suites against before and after =="
python3 task3/run_suite.py -q || STATUS=1

echo "== 4/5  mutation analysis =="
python3 task3/mutants.py > /dev/null || STATUS=1

echo "== 5/5  reproducibility of the artefacts =="
MANIFEST=results/task3/artefacts.sha256
FILES="$RAW/bundle-before.json $RAW/bundle-after.json $RAW/replacement-before.json
       $RAW/replacement-after.json $RAW/bundle-before.txt $RAW/bundle-after.txt
       $RAW/replacement-before.txt $RAW/replacement-after.txt
       results/task3/mutation_matrix.json results/task3/mutation_matrix.txt"
if [ -f "$MANIFEST" ]; then
    shasum -a 256 -c "$MANIFEST" || STATUS=1
else
    # shellcheck disable=SC2086
    shasum -a 256 $FILES > "$MANIFEST"
    echo "  wrote $MANIFEST ($(wc -l < "$MANIFEST" | tr -d ' ') files); rerun to check it"
fi

echo
if [ "$STATUS" -eq 0 ]; then echo "task3 reproduce: OK"; else echo "task3 reproduce: FAILED"; fi
exit $STATUS
