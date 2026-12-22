#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo '{"reward":0.0}' > /logs/verifier/reward.json
python /tests/judge.py
