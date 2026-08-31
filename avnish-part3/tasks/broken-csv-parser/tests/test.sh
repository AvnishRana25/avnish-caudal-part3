#!/bin/bash
cd /app
python -m pytest tests/ -q --junitxml=/logs/verifier/results.xml
RC=$?
if [ $RC -eq 0 ]; then echo 1 > /logs/verifier/reward.txt; else echo 0 > /logs/verifier/reward.txt; fi
