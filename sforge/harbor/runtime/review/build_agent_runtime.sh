#!/bin/sh
# Build the reviewer's agent runtime inside a Node build stage.
#
#   build_agent_runtime.sh <codex|claude-code|none> <version or ""> <target dir>
#
# Produces the layout the SForge harness mounts at /opt/agent-runtime
# (launch/build-agent-runtime.sh in the Infrathon repository): bin/node, the
# agent CLI installed under one prefix, env.sh and .sforge-agent-runtime.json.
# "none" leaves the directory empty, for runs that review through the API
# engine or not at all.
set -eu

agent="${REVIEW_AGENT_RUNTIME:-${1:?agent}}"
# Native Harbor can choose API-only or disabled review in the job overlay.
if [ "${REVIEW_MODE:-}" = off ] || [ "${REVIEW_ENGINE:-}" = api ]; then
  agent=none
fi
version="${2:-}"
target="${3:?target directory}"
mkdir -p "$target"

case "$agent" in
  none)
    exit 0 ;;
  codex)
    package="@openai/codex"; cli="codex"
    [ -n "$version" ] || version="0.177.4" ;;   # stable Codex CLI for reproducible trials
  claude-code)
    package="@anthropic-ai/claude-code"; cli="claude"
    [ -n "$version" ] || version="2.1.341" ;;
  *)
    echo "unsupported review agent: $agent (use codex, claude-code or none)" >&2
    exit 64 ;;
esac
printf '%s' "$version" | grep -Eq '^[0-9A-Za-z][0-9A-Za-z._-]*$' \
  || { echo "unsafe version: $version" >&2; exit 64; }

npm_config_update_notifier=false npm install -g --prefix "$target" "${package}@${version}"
if [ "$version" = "latest" ]; then
  # Record the release npm actually installed. The SForge runtime verifies
  # this value against the CLI's --version before starting a review.
  version="$(node -p 'JSON.parse(require("fs").readFileSync(process.argv[1])).version' \
    "$target/lib/node_modules/$package/package.json")"
  printf '%s' "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' \
    || { echo "unexpected stable release version: $version" >&2; exit 1; }
fi
cp "$(command -v node)" "$target/bin/node"
node_version="$("$target/bin/node" --version)"
PATH="$target/bin:$PATH" "$target/bin/$cli" --version | grep -F "$version" \
  || { echo "installed CLI does not report version $version" >&2; exit 1; }

cat > "$target/env.sh" <<'ENV'
# Sourced before the reviewer agent starts.
export PATH="/opt/agent-runtime/bin:${PATH}"
ENV

tree_sha256="$(
  cd "$target" \
    && find . -type f ! -name .sforge-agent-runtime.json -print0 \
      | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
)"
cat > "$target/.sforge-agent-runtime.json" <<JSON
{
  "schema_version": 1,
  "kind": "sforge-agent-runtime",
  "agent": "$agent",
  "cli": "$cli",
  "version": "$version",
  "node_version": "$node_version",
  "tree_sha256": "$tree_sha256"
}
JSON
chmod -R a+rX,go-w "$target"
echo "built $agent $version (node $node_version, tree $tree_sha256)"
