#!/bin/bash
# Restore the solved state by applying the reference patch.
set -euo pipefail
cd /app
git apply /solution/golden.patch
