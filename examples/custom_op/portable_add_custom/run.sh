#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
BUILD_DIR="${PROJECT_DIR}/build"
OUTPUT_DIR="${PROJECT_DIR}/output"
KERNEL_DIR="${OUTPUT_DIR}/kernel"
MANIFEST_PATH="${KERNEL_DIR}/kernel_artifacts.txt"

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}" "${KERNEL_DIR}"

# Avoid stale read-only artifacts blocking SaveToFile/ATC overwrite.
rm -f "${OUTPUT_DIR}/single_add.air" "${OUTPUT_DIR}/single_add.om"

echo "[1/3] Build custom op deliverables"
cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"

if [[ "${PORTABLE_ADD_SKIP_KERNEL_BUILD:-0}" == "1" ]]; then
  echo "[INFO] Skip add_custom_kernel.py; reuse existing files in ${KERNEL_DIR}"
else
  python3 "${PROJECT_DIR}/add_custom_kernel/add_custom_kernel.py"
fi

mapfile -t KERNEL_FILES < <(find "${KERNEL_DIR}" -mindepth 1 -maxdepth 1 -type f ! -name "kernel_artifacts.txt" -printf "%f\n" | sort)
if [[ ${#KERNEL_FILES[@]} -eq 0 ]]; then
  echo "[ERROR] No kernel artifacts found in ${KERNEL_DIR}"
  exit 1
fi
printf '%s\n' "${KERNEL_FILES[@]}" > "${MANIFEST_PATH}"
echo "[INFO] Kernel artifact manifest generated: ${MANIFEST_PATH}"


echo "[2/3] Build AIR exporter and dump single_add.air"
(
  cd "${OUTPUT_DIR}"
  "${BUILD_DIR}/portable_add_demo_ir"
)

echo "[3/3] Convert AIR to OM"
bash "${PROJECT_DIR}/build_atc.sh"
