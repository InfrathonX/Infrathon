#!/bin/bash
# Harbor verifier entry point (final evaluation).  Runs inside the Judge image:
# scores the final snapshot, merges it with the recorded sforge-submit rounds
# and writes /logs/verifier/reward.json.
set -uo pipefail
exec python3 /opt/infrathon/runtime/infrathon_runtime/run.py final
