#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$repo_root/environment.yml"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "environment.yml not found at $ENV_FILE" >&2
  exit 1
fi

# Resolve conda in a platform-agnostic way.
conda_bin=""
if command -v conda &>/dev/null; then
  conda_bin="$(command -v conda)"
else
  for candidate in \
    "$HOME/miniforge3/bin/conda" \
    "$HOME/mambaforge/bin/conda" \
    "/opt/homebrew/Caskroom/miniforge/base/bin/conda" \
    "/usr/local/Caskroom/miniforge/base/bin/conda"; do
    if [[ -x "$candidate" ]]; then
      conda_bin="$candidate"
      break
    fi
  done
fi

if [[ -z "$conda_bin" ]]; then
  cat >&2 <<'EOF'
conda not found.
Install Miniforge and ensure conda is on PATH:
  Linux/macOS: https://github.com/conda-forge/miniforge
Then re-run this script.
EOF
  exit 1
fi

if [[ "$(basename "${SHELL:-bash}")" == "zsh" ]]; then
  shell_name="zsh"
else
  shell_name="bash"
fi
eval "$("$conda_bin" "shell.${shell_name}" hook)"

env_name="$(awk '/^name:/{print $2; exit}' "$ENV_FILE")"
if [[ -z "$env_name" ]]; then
  env_name="bunching"
fi

if conda env list | awk '{print $1}' | grep -Fxq "$env_name"; then
  echo "Updating existing conda env '$env_name' from $ENV_FILE ..."
  conda env update -f "$ENV_FILE" --prune
else
  echo "Creating conda env '$env_name' from $ENV_FILE ..."
  conda env create -f "$ENV_FILE"
fi

echo "Verifying key Python imports in env '$env_name' ..."
conda run -n "$env_name" python -c "import numpy,pandas,scipy,matplotlib,pyreadstat,KDEpy,tomli; print('python deps ok')"

echo "Python environment setup complete."
echo "Activate with: conda activate $env_name"
