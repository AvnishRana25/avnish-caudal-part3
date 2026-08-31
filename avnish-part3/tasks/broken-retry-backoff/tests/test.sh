#!/bin/bash
pip install requests-mock pytest-timeout
pytest tests/test_retry.py -v --junitxml=/logs/verifier/results.xml
echo $? > /logs/verifier/reward.txt
