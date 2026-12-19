#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <drive.google.com share link | https://xxxx.trycloudflare.com>" >&2
  exit 1
fi

INPUT_URL="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REG_DIR="${REPO_ROOT}/mlops/registry"
TAR_PATH="${REG_DIR}/unseen_multilora_adapters.tar.gz"
ADAPTERS_DIR="${REG_DIR}/adapters"

mkdir -p "${ADAPTERS_DIR}"

if [[ "${INPUT_URL}" == *"drive.google.com"* ]]; then
  echo "[pull-adapters] Downloading from Google Drive CDN via gdown..."
  /home/cipher/.local/bin/uvx gdown --fuzzy "${INPUT_URL}" -O "${TAR_PATH}"
else
  BASE_URL="${INPUT_URL%/}"
  echo "[pull-adapters] Downloading ${BASE_URL}/unseen_multilora_adapters.tar.gz ..."
  curl -fSL "${BASE_URL}/unseen_multilora_adapters.tar.gz" -o "${TAR_PATH}"
fi

echo "[pull-adapters] Extracting into ${ADAPTERS_DIR} ..."
tar -xzf "${TAR_PATH}" -C "${ADAPTERS_DIR}"

echo "[pull-adapters] Verifying Safetensors checkpoints:"
for role in interviewer grader coach; do
  SF="${ADAPTERS_DIR}/${role}-lora/adapter_model.safetensors"
  if [ ! -f "${SF}" ]; then
    echo "[pull-adapters] ERROR: Missing ${SF}" >&2
    exit 1
  fi
  ls -lh "${SF}"
done

echo "[pull-adapters] All 3 trained LoRA adapters are permanently backed up locally!"
