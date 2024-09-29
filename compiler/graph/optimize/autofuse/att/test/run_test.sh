#!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set -e

BASEPATH=$(cd "$(dirname $0)/.."; pwd)
OUTPUT_PATH="${BASEPATH}/output"
BUILD_RELATIVE_PATH="build"

# print usage message
usage() {
  echo "Usage:"
  echo "  sh run_test.sh [-h | --help] [-v | --verbose] [-j<N>] [-u | --ut] [-b | --benchmark] [-c | --cov] [-ascir]"
  echo "                 [--ascend_install_path=<PATH>] [--ascend_3rd_lib_path=<PATH>] [--install_base_dir=<PATH>]"
  echo ""
  echo "Options:"
  echo "    -h, --help       Print usage"
  echo "    -v, --verbose    Display build command"
  echo "    -j<N>            Set the number of threads used for building Att llt, default 8"
  echo "    -u, --ut         Build and execute ut"
  echo "    -b, --benchmark  Run Benchmark test"
  echo "    -c, --cov        Build ut with coverage tag"
  echo "                     Please ensure that the environment has correctly installed lcov, gcov, and genhtml."
  echo "                     and the version matched gcc/g++."
  echo "    -ascir           Support ascir graph"
  echo "        --ascend_install_path=<PATH>"
  echo "                     Set ascend package install path, default /home/jenkins/Ascend/ascend-toolkit/latest/"
  echo "        --ascend_3rd_lib_path=<PATH>"
  echo "                     Set ascend third_party package install path, default ./output/third_party"
  echo "        --install_base_dir=<PATH>"
  echo "                     Set opensdk package install path, default /home/jenkins/Ascend/ascend-toolkit/latest/opensdk/opensdk"
  echo ""
}

# parse and set options
checkopts() {
  THREAD_NUM=8
  ENABLE_ATT_UT="off"
  ENABLE_ATT_ST="off"
  ENABLE_ASCIR="on" #默认开启
  ASCEND_3RD_LIB_PATH="$BASEPATH/../output/third_party"
  ASCEND_INSTALL_PATH="/home/jenkins/Ascend/ascend-toolkit/latest/"
  INSTALL_BASE_DIR="/home/jenkins/Ascend/ascend-toolkit/latest/opensdk/opensdk"
  # Process the options
  parsed_args=$(getopt -a -o usbcj:hv -l ut,benchmark,cov,help,verbose,ascir,ascend_install_path:,ascend_3rd_lib_path:,install_base_dir: -- "$@") || {
    usage
    exit 1
  }

  eval set -- "$parsed_args"

  while true; do
    case "$1" in
      -u | --ut)
        ENABLE_ATT_UT="on"
        shift
        ;;
      -s | --st)
        ENABLE_ATT_ST="on"
        shift
        ;;
      -h | --help)
        usage
        exit 0
        ;;
      -j)
        THREAD_NUM="$2"
        shift 2
        ;;
      --ascend_3rd_lib_path)
        ASCEND_3RD_LIB_PATH="$(realpath $2)"
        shift 2
        ;;
      --ascend_install_path)
        ASCEND_INSTALL_PATH="$(realpath $2)"
        shift 2
        ;;
      --install_base_dir)
        INSTALL_BASE_DIR="$(realpath $2)"
        shift 2
        ;;
      --)
        shift
        break
        ;;
      -ascir | --ascir)
        ENABLE_ASCIR="on"
        shift
        ;;
      *)
        echo "Undefined option: $1"
        usage
        exit 1
        ;;
    esac
  done
}

mk_dir() {
  local create_dir="$1"  # the target to make
  mkdir -pv "${create_dir}"
  echo "created ${create_dir}"
}

# Att llt build start
cmake_generate_make() {
  local build_path="$1"
  local cmake_args="$2"
  mk_dir "${build_path}"
  cd "${build_path}"
  cmake ${cmake_args} ..
  if [ 0 -ne $? ]; then
    echo "execute command: cmake ${cmake_args} .. failed."
    exit 1
  fi
}

# create build path
build_att() {
  echo "create build directory and build Att llt"
  cd "${BASEPATH}"

  BUILD_PATH="${BASEPATH}/${BUILD_RELATIVE_PATH}/"
  CMAKE_ARGS="-D ENABLE_OPEN_SRC=True \
              -D ASCEND_3RD_LIB_PATH=${ASCEND_3RD_LIB_PATH} \
              -D ASCEND_INSTALL_PATH=${ASCEND_INSTALL_PATH} \
              -D INSTALL_BASE_DIR=${INSTALL_BASE_DIR} \
              -D CMAKE_INSTALL_PREFIX=${OUTPUT_PATH} \
              -D RUN_TEST=0"
  if [[ "X$ENABLE_ASCIR" = "Xon" ]]; then
      CMAKE_ARGS+=" -D DEFINE_ASCIR=1"
  fi

  echo "CMAKE_ARGS is: $CMAKE_ARGS"
  cmake_generate_make "${BUILD_PATH}" "${CMAKE_ARGS}"

  if [[ "X$ENABLE_ATT_UT" = "Xon" ]]; then
      make att_ut
  fi
  if [[ "X$ENABLE_ATT_ST" = "Xon" ]]; then
      make att_st
  fi

  if [ 0 -ne $? ]; then
    echo "execute command: cmake && make failed."
    return 1
  fi
  echo "Att build success!"
}

main() {
  cd "${BASEPATH}"
  checkopts "$@"

  g++ -v
  mk_dir ${OUTPUT_PATH}
  echo "---------------- Att llt build start ----------------"
  build_att || { echo "Att llt build failed."; exit 1; }
  echo "---------------- Att llt build finished ----------------"

  if [[ "X$ENABLE_ATT_UT" = "Xon" ]]; then
    cp ${BUILD_PATH}/test/ut/att_ut ${OUTPUT_PATH}
    RUN_TEST_CASE=${OUTPUT_PATH}/att_ut && ${RUN_TEST_CASE}
    echo "Generating coverage statistics, please wait..."
    cd "${BASEPATH}"
    rm -rf ${BASEPATH}/cov
    mk_dir ${BASEPATH}/cov
    lcov -c \
      -d ${BUILD_RELATIVE_PATH}/CMakeFiles/att.dir \
      -o cov/tmp.info
    lcov -r cov/tmp.info '*/output/*' '*/${BUILD_RELATIVE_PATH}/opensrc/*' '*/${BUILD_RELATIVE_PATH}/proto/*' '*/third_party/*' '*/tests/*' '/usr/*' -o cov/coverage.info
    cd "${BASEPATH}/cov"
    genhtml coverage.info
  fi
  if [[ "X$ENABLE_ATT_ST" = "Xon" ]]; then
    cp ${BUILD_PATH}/test/st/att_st ${OUTPUT_PATH}
    RUN_TEST_CASE=${OUTPUT_PATH}/att_st && ${RUN_TEST_CASE}
    echo "Generating coverage statistics, please wait..."
    cd "${BASEPATH}"
    rm -rf ${BASEPATH}/cov
    mk_dir ${BASEPATH}/cov
    lcov -c \
      -d ${BUILD_RELATIVE_PATH}/CMakeFiles/att.dir \
      -o cov/tmp.info
    lcov -r cov/tmp.info '*/output/*' '*/${BUILD_RELATIVE_PATH}/opensrc/*' '*/${BUILD_RELATIVE_PATH}/proto/*' '*/third_party/*' '*/tests/*' '/usr/*' -o cov/coverage.info
    cd "${BASEPATH}/cov"
    genhtml coverage.info
  fi

  echo "---------------- Att llt finished ----------------"
}

main "$@"
