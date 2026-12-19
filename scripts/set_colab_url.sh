#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <https://xxxx.trycloudflare.com/v1 | clear>" >&2
  exit 1
fi

NEW_URL="$1"
if [ "${NEW_URL}" = "clear" ]; then
  NEW_URL=""
else
  # Normalize trailing slash and ensure /v1 suffix
  NEW_URL="${NEW_URL%/}"
  if [[ "${NEW_URL}" != */v1 ]]; then
    NEW_URL="${NEW_URL}/v1"
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SETTINGS_FILE="${SCRIPT_DIR}/../config/settings.yaml"

python3 - "${SETTINGS_FILE}" "${NEW_URL}" <<'PY'
import re
import sys
from pathlib import Path

settings_path = Path(sys.argv[1])
new_url = sys.argv[2]

text = settings_path.read_text(encoding="utf-8")
updated, count = re.subn(
    r'(?m)^(\s*primary_base_url:\s*).*$',
    rf'\1"{new_url}"',
    text,
    count=1,
)
if count != 1:
    raise SystemExit("Could not find inference.primary_base_url in config/settings.yaml")

settings_path.write_text(updated, encoding="utf-8")
print(f"[colab-bridge] Updated inference.primary_base_url -> {new_url!r}")
PY
