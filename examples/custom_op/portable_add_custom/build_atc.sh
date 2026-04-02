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

export ASCEND_CUSTOM_OPP_PATH="${OUTPUT_DIR}"
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=1

"${ATC_BIN}" \
  --model="${AIR_PATH}" \
  --framework=1 \
  --output="${OM_PATH%.*}" \
  --soc_version=Ascend910B1 \
  --log=debug \
  > "${OUTPUT_DIR}/atc_conversion.log" 2>&1

echo "[INFO] ATC done: ${OM_PATH}"
