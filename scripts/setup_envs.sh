#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/2] Python: Creating conda env from environment.yml"
"$repo_root/scripts/setup_python_env.sh"

echo "[2/2] Julia: Instantiating local project"
if ! command -v julia &>/dev/null; then
  cat >&2 <<'EOF'
julia not found on PATH.
Install Julia (recommended: juliaup) and retry:
  https://julialang.org/downloads/
EOF
  exit 1
fi

julia --project="$repo_root" "$repo_root/scripts/setup_julia_env.jl"

echo "All environments ready."
