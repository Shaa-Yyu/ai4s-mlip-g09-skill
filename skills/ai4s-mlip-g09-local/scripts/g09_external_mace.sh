#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${AI4S_ROOT:-}" ]]; then
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$AI4S_ROOT/cache/xdg}"
  export TORCH_HOME="${TORCH_HOME:-$AI4S_ROOT/cache/torch}"
  export HF_HOME="${HF_HOME:-$AI4S_ROOT/cache/huggingface}"
fi
if [[ -n "${AI4S_ROOT:-}" && -x "$AI4S_ROOT/.venv/bin/python" ]]; then
  MLIP_PY="$AI4S_ROOT/.venv/bin/python"
else
  MLIP_PY="$(command -v python3 || command -v python)"
fi
exec "$MLIP_PY" "$SCRIPT_DIR/g09_external_mace.py" "$@"
