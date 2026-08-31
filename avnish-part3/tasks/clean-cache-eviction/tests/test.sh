#!/bin/bash
set -uo pipefail
cd /app
pytest tests/test_lru.py -v --junitxml=/logs/verifier/results.xml
if [ $? -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
