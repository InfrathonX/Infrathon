#!/bin/bash
# Install @reference@. Keep files flat for Harbor archive extraction.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd @cwd@
export GIT_CEILING_DIRECTORIES="$PWD"
@install@

ROUNDS="${INFRATHON_ORACLE_SUBMISSIONS:-1}"
COOLDOWN="$(python3 -c 'import json; print(int(json.load(open("/infrathon/outbox/ready")).get("cooldown_seconds") or 0))' 2>/dev/null || echo 0)"
for ((round = 1; round <= ROUNDS; round++)); do
  started=${SECONDS}
  sforge-submit --details
  if (( round < ROUNDS )); then
    # The cooldown counts from the accepted submission.
    remaining=$(( COOLDOWN + 2 - (SECONDS - started) ))
    if (( remaining > 0 )); then sleep "${remaining}"; fi
  fi
done
if (( ROUNDS > 0 )); then
  sforge-submit --list
fi
