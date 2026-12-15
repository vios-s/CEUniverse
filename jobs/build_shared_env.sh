#!/usr/bin/env bash
# MIT License — Copyright (c) 2026 CEUniverse authors
set -euo pipefail

ROOT="${CEU_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOCK_FILE="$ROOT/requirements/cu126.lock"

unset HF_HUB_ENABLE_HF_TRANSFER || true
export UV_CACHE_DIR="/tmp/uv-cache"
export UV_LINK_MODE="copy"
mkdir -p "$UV_CACHE_DIR"

echo "Installing uv==0.7.8 into /tmp/uvbin ..."
rm -rf /tmp/uvbin
python3.12 -m pip install --quiet --target /tmp/uvbin uv==0.7.8
UV_BIN="/tmp/uvbin/bin/uv"
if [[ ! -x "$UV_BIN" ]]; then
    UV_BIN="$(find /tmp/uvbin -name uv -type f | head -n 1)"
fi
UV_VER="$("$UV_BIN" --version 2>&1)"
echo "Using $UV_BIN ($UV_VER)"

export UV_PYTHON_INSTALL_DIR="/pvc/python"
mkdir -p /pvc/python /pvc/envs /pvc/hf /pvc/cache
"$UV_BIN" python install 3.12
PY312="$(find /pvc/python -maxdepth 4 -name python3.12 -type f | head -n 1)"
echo "Installed Python at $PY312"

ENV_DIR="/pvc/envs/ceu-cu126"
rm -rf "$ENV_DIR"
"$UV_BIN" venv "$ENV_DIR" --python "$PY312"
"$UV_BIN" pip sync --torch-backend cu126 "$LOCK_FILE" --python "$ENV_DIR/bin/python"

SMOKE_OUT="$("$ENV_DIR/bin/python" -c "import torch, diffusers, transformers, peft, einops; print(torch.__version__, diffusers.__version__, transformers.__version__, peft.__version__, einops.__version__)")"
echo "Smoke check: $SMOKE_OUT"
if [[ "$SMOKE_OUT" != "2.14.1+cu126 0.43.0 5.26.0 0.22.0 "* ]]; then
    echo "ERROR: unexpected smoke versions: $SMOKE_OUT" >&2
    exit 1
fi

FREEZE_OUT="$("$UV_BIN" pip freeze --python "$ENV_DIR/bin/python")"
"$ENV_DIR/bin/python" - "$LOCK_FILE" "$ENV_DIR/ENV_INFO.json" "$UV_VER" "$FREEZE_OUT" <<'PYEOF'
import hashlib, json, platform, sys
from datetime import datetime, timezone

lock_path, out_path, uv_ver, freeze_out = sys.argv[1:5]
h = hashlib.sha256(open(lock_path, "rb").read()).hexdigest()
info = {
    "lock_file": lock_path,
    "lock_sha256": h,
    "uv_version": uv_ver,
    "python_version": platform.python_version(),
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "pip_freeze": freeze_out.splitlines(),
}
open(out_path, "w").write(json.dumps(info, indent=2))
PYEOF

echo "Shared env ready at $ENV_DIR"
