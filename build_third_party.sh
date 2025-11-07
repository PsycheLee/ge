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

if [ -z "$BASEPATH" ]; then
  BASEPATH=$(cd "$(dirname $0)"; pwd)
fi

THIRD_PARTY_CMAKE_DIR="cmake/third_party" # cmake 入口脚本路径
OUTPUT_PATH="${BASEPATH}/output/third_party" # 输出路径
BUILD_RELATIVE_PATH="build/third_party" # 编译路径
BUILD_PATH="${BASEPATH}/${BUILD_RELATIVE_PATH}"
THIRD_PARTY_LIB_DIR=$1 # 三方库路径
THIRD_PARTY_LIB="${BASEPATH}/build/open_source-temp" # 三方库路径
VERBOSE=""
THREAD_NUM=8

if [ ! -e "${BASEPATH}/base/metadef" ]; then #
  echo "Not open source develop enviroment."
  OPENSOURCE_ENV=FALSE
else
  if [ -L "${BASEPATH}/base/metadef" ]; then #
    echo "Not open source develop enviroment."
    OPENSOURCE_ENV=FALSE
  else
    echo "Open source develop enviroment."
    OPENSOURCE_ENV=TRUE
  fi
fi

# build start
cmake_generate_make() {
  local build_path="$1"
  local cmake_args="$2"
  mkdir -pv "${build_path}"
  mkdir -pv "${THIRD_PARTY_LIB}"
  cp -r ${THIRD_PARTY_LIB_DIR}/* ${THIRD_PARTY_LIB}
  cp -r ${THIRD_PARTY_LIB_DIR}/makeself ${OUTPUT_PATH}
  cd "${build_path}"
  echo "${cmake_args}"
  cmake ${cmake_args} "../../$THIRD_PARTY_CMAKE_DIR"
  if [ 0 -ne $? ]; then
    echo "execute command: cmake ${cmake_args} .. failed."
    exit 1
  fi
}

# create build path
build_third_party() {
  echo "create build directory and build third_party package"
  cd "${BASEPATH}"

  CMAKE_ARGS="-D CMAKE_INSTALL_PREFIX=${OUTPUT_PATH} \
              -D CMAKE_OPENSOURCE_ENV=${OPENSOURCE_ENV} \
              -D CMAKE_THIRD_PARTY_LIB_DIR=${THIRD_PARTY_LIB}"

  echo "CMAKE_ARGS is: $CMAKE_ARGS"
  # make clean
  [ -d "${BUILD_PATH}" ] && rm -rf "${BUILD_PATH}"
  cmake_generate_make "${BUILD_PATH}" "${CMAKE_ARGS}"
  make ${VERBOSE} select_targets -j${THREAD_NUM} && make install
}

main() {
  cd "${BASEPATH}"
  mkdir -pv ${OUTPUT_PATH}
  build_third_party || { echo "third_party package build failed."; exit 1; }
  echo "---------------- third_party package build finished ----------------"
}

main "$@"
