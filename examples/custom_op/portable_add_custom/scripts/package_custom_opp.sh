#!/usr/bin/env bash
set -euo pipefail

HOST_LIB=""
TARGET_LIB=""
TARGET_OS=""
TARGET_CPU=""
OP_TYPE=""
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage:
  bash scripts/package_custom_opp.sh \
    --host-lib <path-to-libcust_opapi.so> \
    --target-lib <path-to-target-so> \
    --target-os <linux> \
    --target-cpu <x86_64|aarch64> \
    --op-type <PortableAddCustomOp> \
    --out <output/custom_opp>
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host-lib)
      HOST_LIB="$2"
      shift 2
      ;;
    --target-lib)
      TARGET_LIB="$2"
      shift 2
      ;;
    --target-os)
      TARGET_OS="$2"
      shift 2
      ;;
    --target-cpu)
      TARGET_CPU="$2"
      shift 2
      ;;
    --op-type)
      OP_TYPE="$2"
      shift 2
      ;;
    --out)
      OUT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${HOST_LIB}" || -z "${TARGET_LIB}" || -z "${TARGET_OS}" || -z "${TARGET_CPU}" || -z "${OP_TYPE}" || -z "${OUT_DIR}" ]]; then
  echo "[ERROR] Missing required arguments."
  usage
  exit 1
fi

if [[ ! -r "${HOST_LIB}" ]]; then
  echo "[ERROR] Host library is not readable: ${HOST_LIB}"
  exit 1
fi
if [[ ! -r "${TARGET_LIB}" ]]; then
  echo "[ERROR] Target library is not readable: ${TARGET_LIB}"
  exit 1
fi

mkdir -p "${OUT_DIR}"
mkdir -p "${OUT_DIR}/op_proto/lib/${TARGET_OS}/${TARGET_CPU}"

cp -f "${HOST_LIB}" "${OUT_DIR}/libcust_opapi.so"
cp -f "${TARGET_LIB}" "${OUT_DIR}/op_proto/lib/${TARGET_OS}/${TARGET_CPU}/lib${OP_TYPE}_target.so"

echo "[INFO] custom_opp packaged to: ${OUT_DIR}"
echo "[INFO] host lib : ${OUT_DIR}/libcust_opapi.so"
echo "[INFO] target so: ${OUT_DIR}/op_proto/lib/${TARGET_OS}/${TARGET_CPU}/lib${OP_TYPE}_target.so"
