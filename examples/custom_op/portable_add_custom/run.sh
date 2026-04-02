#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${SCRIPT_DIR}"
BUILD_DIR="${PROJECT_DIR}/build"
OUTPUT_DIR="${PROJECT_DIR}/output"
KERNEL_DIR="${OUTPUT_DIR}/kernel"
MANIFEST_PATH="${KERNEL_DIR}/kernel_artifacts.txt"
CUSTOM_OPP_DIR="${OUTPUT_DIR}/custom_opp"
MODEL_PATH="${OUTPUT_DIR}/single_add.om"
ACL_CONFIG_PATH="${PROJECT_DIR}/src/acl.json"

RUN_COMPILE_CUSTOM_OP=0
RUN_GEN_AIR=0
RUN_CONVERT_OM=0
RUN_BUILD_OM_DEMO=0
RUN_RUN_OM=0
ANY_STEP_SELECTED=0
SKIP_KERNEL_BUILD="${PORTABLE_ADD_SKIP_KERNEL_BUILD:-0}"
CONFIGURED=0
OM_DEMO_BUILT=0

usage() {
  cat <<'EOF'
Usage:
  bash run.sh [options]

Options:
  --compile-custom-op      仅执行自定义算子编译（cust_opapi + kernel + custom_opp 打包）
  --gen-air                仅执行 AIR 生成（single_add.air）
  --convert-om             仅执行 AIR -> OM（single_add.om）
  --build-om-demo          仅编译 OM 运行 demo 二进制（portable_add_demo_om）
  --run-om                 仅执行 OM 加载与推理
  --skip-kernel-build      跳过 add_custom_kernel.py，复用已有 output/kernel/*
  --model <path>           指定 OM 路径（默认: output/single_add.om）
  --acl-config <path>      指定 acl.json 路径（默认: src/acl.json）
  -h, --help               显示帮助

说明:
  1. 若不传任何步骤参数，默认执行全流程：
     compile-custom-op -> gen-air -> convert-om -> build-om-demo -> run-om
  2. 可组合多个步骤参数，脚本会按上述固定顺序执行。
  3. 可通过环境变量设置 target 打包参数：
     PORTABLE_ADD_HOST_ENV_OS / PORTABLE_ADD_HOST_ENV_CPU / PORTABLE_ADD_TARGET_SO
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --compile-custom-op)
      RUN_COMPILE_CUSTOM_OP=1
      ANY_STEP_SELECTED=1
      ;;
    --gen-air)
      RUN_GEN_AIR=1
      ANY_STEP_SELECTED=1
      ;;
    --convert-om)
      RUN_CONVERT_OM=1
      ANY_STEP_SELECTED=1
      ;;
    --build-om-demo)
      RUN_BUILD_OM_DEMO=1
      ANY_STEP_SELECTED=1
      ;;
    --run-om)
      RUN_RUN_OM=1
      ANY_STEP_SELECTED=1
      ;;
    --skip-kernel-build)
      SKIP_KERNEL_BUILD=1
      ;;
    --model)
      shift
      if [[ $# -eq 0 ]]; then
        echo "[ERROR] --model requires a path"
        exit 1
      fi
      MODEL_PATH="$1"
      ;;
    --acl-config)
      shift
      if [[ $# -eq 0 ]]; then
        echo "[ERROR] --acl-config requires a path"
        exit 1
      fi
      ACL_CONFIG_PATH="$1"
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
  shift
done

if [[ ${ANY_STEP_SELECTED} -eq 0 ]]; then
  RUN_COMPILE_CUSTOM_OP=1
  RUN_GEN_AIR=1
  RUN_CONVERT_OM=1
  RUN_BUILD_OM_DEMO=0
  RUN_RUN_OM=1
fi

if [[ "${MODEL_PATH}" != /* ]]; then
  MODEL_PATH="${PROJECT_DIR}/${MODEL_PATH}"
fi
if [[ "${ACL_CONFIG_PATH}" != /* ]]; then
  ACL_CONFIG_PATH="${PROJECT_DIR}/${ACL_CONFIG_PATH}"
fi

TOTAL_STEPS=$((RUN_COMPILE_CUSTOM_OP + RUN_GEN_AIR + RUN_CONVERT_OM + RUN_BUILD_OM_DEMO + RUN_RUN_OM))
CURRENT_STEP=0

mkdir -p "${BUILD_DIR}" "${OUTPUT_DIR}" "${KERNEL_DIR}"

detect_jobs() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi

  if command -v sysctl >/dev/null 2>&1; then
    sysctl -n hw.ncpu
    return
  fi

  echo 8
}

JOBS="$(detect_jobs)"

ensure_configure() {
  if [[ ${CONFIGURED} -eq 0 ]]; then
    cmake -S "${PROJECT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
    CONFIGURED=1
  fi
}

build_target() {
  local target="$1"
  ensure_configure
  cmake --build "${BUILD_DIR}" --target "${target}" -j"${JOBS}"
}

if [[ ${RUN_COMPILE_CUSTOM_OP} -eq 1 ]]; then
  CURRENT_STEP=$((CURRENT_STEP + 1))
  echo "[${CURRENT_STEP}/${TOTAL_STEPS}] Build custom op deliverables"

  build_target "cust_opapi"

  if [[ "${SKIP_KERNEL_BUILD}" == "1" ]]; then
    echo "[INFO] Skip add_custom_kernel.py; reuse existing files in ${KERNEL_DIR}"
  else
    python3 "${PROJECT_DIR}/add_custom_kernel/add_custom_kernel.py"
  fi

  mapfile -t KERNEL_FILES < <(find "${KERNEL_DIR}" -mindepth 1 -maxdepth 1 -type f ! -name "kernel_artifacts.txt" -exec basename {} \; | sort)
  if [[ ${#KERNEL_FILES[@]} -eq 0 ]]; then
    echo "[ERROR] No kernel artifacts found in ${KERNEL_DIR}"
    exit 1
  fi
  printf '%s\n' "${KERNEL_FILES[@]}" > "${MANIFEST_PATH}"
  echo "[INFO] Kernel artifact manifest generated: ${MANIFEST_PATH}"

  HOST_ENV_OS="${PORTABLE_ADD_HOST_ENV_OS:-linux}"
  HOST_ENV_CPU="${PORTABLE_ADD_HOST_ENV_CPU:-x86_64}"
  TARGET_SO="${PORTABLE_ADD_TARGET_SO:-${OUTPUT_DIR}/libcust_opapi.so}"
  if [[ "${TARGET_SO}" != /* ]]; then
    TARGET_SO="${PROJECT_DIR}/${TARGET_SO}"
  fi

  bash "${PROJECT_DIR}/scripts/package_custom_opp.sh" \
    --host-lib "${OUTPUT_DIR}/libcust_opapi.so" \
    --target-lib "${TARGET_SO}" \
    --target-os "${HOST_ENV_OS}" \
    --target-cpu "${HOST_ENV_CPU}" \
    --op-type "PortableAddCustomOp" \
    --out "${CUSTOM_OPP_DIR}"
fi

if [[ ${RUN_GEN_AIR} -eq 1 ]]; then
  CURRENT_STEP=$((CURRENT_STEP + 1))
  echo "[${CURRENT_STEP}/${TOTAL_STEPS}] Build AIR exporter and dump single_add.air"

  rm -f "${OUTPUT_DIR}/single_add.air"
  build_target "portable_add_demo_ir"
  (
    cd "${OUTPUT_DIR}"
    "${BUILD_DIR}/portable_add_demo_ir"
  )
fi

if [[ ${RUN_CONVERT_OM} -eq 1 ]]; then
  CURRENT_STEP=$((CURRENT_STEP + 1))
  echo "[${CURRENT_STEP}/${TOTAL_STEPS}] Convert AIR to OM"

  rm -f "${OUTPUT_DIR}/single_add.om"
  bash "${PROJECT_DIR}/build_atc.sh"
fi

if [[ ${RUN_BUILD_OM_DEMO} -eq 1 ]]; then
  CURRENT_STEP=$((CURRENT_STEP + 1))
  echo "[${CURRENT_STEP}/${TOTAL_STEPS}] Build OM runtime demo executable"

  build_target "portable_add_demo_om"
  OM_DEMO_BUILT=1
fi

if [[ ${RUN_RUN_OM} -eq 1 ]]; then
  CURRENT_STEP=$((CURRENT_STEP + 1))
  echo "[${CURRENT_STEP}/${TOTAL_STEPS}] Run OM with ACL demo executable"

  if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "[ERROR] OM file not found: ${MODEL_PATH}"
    exit 1
  fi
  if [[ ! -f "${ACL_CONFIG_PATH}" ]]; then
    echo "[ERROR] ACL config file not found: ${ACL_CONFIG_PATH}"
    exit 1
  fi
  MODEL_PATH="$(cd "$(dirname "${MODEL_PATH}")" && pwd)/$(basename "${MODEL_PATH}")"
  ACL_CONFIG_PATH="$(cd "$(dirname "${ACL_CONFIG_PATH}")" && pwd)/$(basename "${ACL_CONFIG_PATH}")"

  if [[ ${OM_DEMO_BUILT} -eq 0 ]]; then
    build_target "portable_add_demo_om"
  fi
  (
    cd "${BUILD_DIR}"
    unset ASCEND_CUSTOM_OPP_PATH
    export ASCEND_GLOBAL_LOG_LEVEL=0
    export ASCEND_SLOG_PRINT_TO_STDOUT=1
    ./portable_add_demo_om "${MODEL_PATH}" "${ACL_CONFIG_PATH}" > "${OUTPUT_DIR}/run_om.log" 2>&1
  )
fi

echo "[INFO] Done."
