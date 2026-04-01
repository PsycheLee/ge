#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
OUTPUT_DIR="${PROJECT_DIR}/output"

AIR_PATH="${OUTPUT_DIR}/single_add.air"
OM_PATH="${OUTPUT_DIR}/single_add.om"
ATC_BIN="atc"

if [[ -n "${ASCEND_HOME_PATH:-}" && -x "${ASCEND_HOME_PATH}/bin/atc" ]]; then
  ATC_BIN="${ASCEND_HOME_PATH}/bin/atc"
fi

if [[ ! -f "${AIR_PATH}" ]]; then
  echo "[ERROR] AIR file not found: ${AIR_PATH}"
  echo "Please run ./run.sh first to generate ./output/single_add.air"
  exit 1
fi

# 本 sample 的 GE 交付件 libcust_opapi.so 直接输出在 output/ 目录下，
# 因此 ATC 侧需要将 ASCEND_CUSTOM_OPP_PATH 指向 output/。
export ASCEND_CUSTOM_OPP_PATH="${OUTPUT_DIR}:${ASCEND_CUSTOM_OPP_PATH:-}"

"${ATC_BIN}" \
  --model="${AIR_PATH}" \
  --framework=1 \
  --output="${OM_PATH%.*}" \
  --soc_version=Ascend910B1

echo "[INFO] ATC done: ${OM_PATH}"
