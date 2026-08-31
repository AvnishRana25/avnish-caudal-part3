#!/bin/bash
# Run the test suite against either version of the repository.
#   ./run.sh before   -> the unsolved repository (a "NOP" run)
#   ./run.sh after    -> the submitted reference solution (an "oracle" run)
set -u
VERSION="${1:-after}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
cp "$HERE/$VERSION/pricing.py" "$WORK/"
cp -R "$HERE/tests" "$WORK/"
cd "$WORK" && PYTHONPATH="$WORK" python3 -m pytest tests/ -v
RC=$?
rm -rf "$WORK"
echo "--- $VERSION: exit code $RC ---"
exit $RC
