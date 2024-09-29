  #!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# print usage message
usage() {
  echo "Usage:"
  echo "  sh build.sh [-h | help] [--build_type=<gen|clean>] [--test=<flash_attention>] [--target=<code|data>]"
  echo "              [--ascend_install_path=<PATH>] [--ascend_3rd_lib_path=<PATH>]"
  echo ""
  echo "Options:"
  echo "    -h, help       Print usage"
  echo "    --test         test demo project(flash_attention), for examples: -t flash_attention"
  echo "    --build_type   build type mode, support <gen|clean>, default gen mode,
                           gen mode: generator tiling func, tiling st project or generator tiling data result
                           clean mode: clean st project build files"
  echo "    --target       target type, support <code|data>, must set one target type in gen mode"
  echo "                   code: build user ascend ir and generator tiling_func.cc/tiling_data.h and other "
  echo "                   tiling st project files"
  echo "                   data:build st project and generator tiling data result"
  echo "    --ascend_install_path=<PATH>"
  echo "      Set ascend package install path, default /usr/local/Ascend/ascend-toolkit/latest"
  echo "    --ascend_3rd_lib_path=<PATH>"
  echo "      Set ascend third_party package install path, default ./output/third_party"
  echo ""
}

# if used in yellow zone, should modify this path
export INSTALL_BASE_DIR=/home/zhangshengjie/Ascend/latest/opensdk/opensdk
# to set ATT_PROJECT_PATH
export ATT_PROJECT_PATH=/home/zhangshengjie/code/ASCGEN2/ascgen-dev/att
# sample的目录
SAMPLE_PATH=$(dirname "$(realpath $0)")
# ATT的目录
PROJECT_PATH=${ATT_PROJECT_PATH}
# demo(flash_attention)的目录
DEMO_PATH=${SAMPLE_PATH}"/examples/"
# 给用户构图/自定义算子的目录
USER_SRC_PATH=${SAMPLE_PATH}"/user_src"
OPENSDK_RELATIVE_LIB_DIR="lib/"
BUILD_RELATIVE_PATH="build/"
CMAKE_BUILD_TYPE="gen" # gen | clean
GEN_TARGET="" # code | data
TEST_SRC="" # flash_attention or none
THREAD_NUM=8

PrepareAscirDepends() {
  # depends的目录
  DEPENDS_PATH_DIR=${SAMPLE_PATH}"/depends/"
  ASCIR_RELATIVE_PATH="/ascir/"
  ASCIR_PATH=${PROJECT_PATH}${ASCIR_RELATIVE_PATH}
  # TODO it will deleted when ascir_ops.h and libascir_meta.so is in pkg, copy ascir depends
  if [ ! -d ${DEPENDS_PATH_DIR} ]; then
    echo "mkdir ${DEPENDS_PATH_DIR}"
    mkdir ${DEPENDS_PATH_DIR}
  fi
  if [ ! -d ${DEPENDS_PATH_DIR}${ASCIR_RELATIVE_PATH} ]; then
    echo "cp -rf ${ASCIR_PATH} ${DEPENDS_PATH_DIR}${ASCIR_RELATIVE_PATH}"
    cp -rf ${ASCIR_PATH} ${DEPENDS_PATH_DIR}${ASCIR_RELATIVE_PATH}
  fi
}

CMakeCommand() {
  mkdir ${BUILD_RELATIVE_PATH}
  cd ${BUILD_RELATIVE_PATH}
  cmake ../
}
PrepareLib() {
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${INSTALL_BASE_DIR}"/lib/"
  export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:${ASCEND_3RD_LIB_PATH}
  # 拷贝so到链接位置
  ATT_LIB_RELATIVE_NAME="libatt.so"
  SYMENGINE_LIB_RELATIVE_NAME="libsymengine.so"
  SYMENGINE_LIB_RELATIVE_DIR="../output/third_party/symengine/lib/"
  # depend opensdk
  INSTALL_OPENSDK_LIB_PATH=${INSTALL_BASE_DIR}"/lib/"
  # depend att
  ATT_LIB_FULL_NAME=${PROJECT_PATH}/${BUILD_RELATIVE_PATH}${ATT_LIB_RELATIVE_NAME}
  # depend third party
  SYMENGINE_LIB_FULL_NAME=${PROJECT_PATH}"/"${SYMENGINE_LIB_RELATIVE_DIR}${SYMENGINE_LIB_RELATIVE_NAME}
  # 临时方案，后续会把libatt.so和libsymengine.so放在Ascend包中
  if [ ! -f ${ATT_LIB_FULL_NAME} ]; then
    echo "WARNING:${ATT_LIB_FULL_NAME} is not exist, need to make libatt.so first!"
    exit 0
  fi
  echo "copy from ${ATT_LIB_FULL_NAME} to ${INSTALL_OPENSDK_LIB_PATH}"
  sudo cp ${ATT_LIB_FULL_NAME} ${INSTALL_OPENSDK_LIB_PATH}
  # install libsymengine.so
  if [ ! -f ${SYMENGINE_LIB_FULL_NAME} ]; then
    echo "WARNING:${SYMENGINE_LIB_FULL_NAME} is not exist, need to run build_third_party.sh first to make libsymengine.so!"
    exit 0
  fi
  echo "copy from ${SYMENGINE_LIB_FULL_NAME} to ${INSTALL_OPENSDK_LIB_PATH}"
  sudo cp ${SYMENGINE_LIB_FULL_NAME} ${INSTALL_OPENSDK_LIB_PATH}
}

DeployDemoCase() {
  if [ -n "$DEMO_PATH$TEST_SRC" ]; then
    # copy path
    echo "cp -rf ${DEMO_PATH}${TEST_SRC}"/user_src" ${SAMPLE_PATH}"
    cp -rf ${DEMO_PATH}${TEST_SRC}"/user_src" ${SAMPLE_PATH}
  fi
}

CheckGenCodeSuccess() {
  if [ $? -eq 0 ]; then
    # 检查是否存在匹配 *tiling*.cpp 的文件
    if [ -z "$(ls *tiling*.cpp 2> /dev/null)" ]; then
      echo "No matching .cpp file found."
      exit 1
    fi
    # 检查是否存在匹配 *tiling*.h 的文件
    if [ -z "$(ls *tiling*.h 2> /dev/null)" ]; then
      echo "No matching .h file found."
      exit 1
    fi
    echo "Gen tiling code successfully."
  else
    echo "Gen tiling code failed, please turn log on and check log."
    exit 1
  fi
}

ExecuteDataGen() {
  chmod 777 *
  ST_PROJECT_RELATIVE_PATH="st_project"
  cp data_gen ${SAMPLE_PATH}"/"${ST_PROJECT_RELATIVE_PATH}
  echo "cd ${SAMPLE_PATH}/${ST_PROJECT_RELATIVE_PATH}"
  cd ${SAMPLE_PATH}"/"${ST_PROJECT_RELATIVE_PATH}
  ./data_gen input_shapes.json | tee st_data_output.log
}

BuildCodeOrData() {
  if [ "$CMAKE_BUILD_TYPE" != "gen" ]; then
    echo "please input -g or --gen if you want to gen code | data"
    exit 1
  fi
  if [ "$TEST_SRC" != "" ]; then
    DeployDemoCase
  fi
#  PrepareAscirDepends
  PrepareLib
  CMakeCommand
  if [ "$GEN_TARGET" == "code" ]; then
    echo "Generating code..."
    # 生成ST代码
    make code_gen -j${THREAD_NUM}
    chmod 777 *
    ./code_gen
    # 校验文件是否成功生成
    CheckGenCodeSuccess
    cp *.cpp *.h input_shapes.json ${SAMPLE_PATH}/st_project/
  elif [ "$GEN_TARGET" == "data" ]; then
    echo "Generating data..."
    # 生成ST数据
    make data_gen -j${THREAD_NUM}
    chmod 777 *
    ExecuteDataGen
  fi
}

CleanProject() {
  echo "Clean the project..."
  echo "rm -rf ${SAMPLE_PATH}/${BUILD_RELATIVE_PATH}"
  rm -rf ${SAMPLE_PATH}/${BUILD_RELATIVE_PATH}
}

# check value of example name
# usage: check_example example_name
check_example() {
  arg_value="$1"
  if [ "$arg_value" != "flash_attention" ]; then
    echo "Invalid value $arg_value for option --$2"
    usage
    exit 1
  fi
}

# check value of build_type option
# usage: check_build_type build_type
check_build_type() {
  arg_value="$1"
  if [ "$arg_value" != "gen" ] && [ "$arg_value" != "clean" ]; then
    echo "Invalid value $arg_value for option --$2"
    usage
    exit 1
  fi
}

# usage: check_target target
check_target() {
  arg_value="$1"
  if [ "$arg_value" != "code" ] && [ "$arg_value" != "data" ]; then
    echo "Invalid value $arg_value for option --$2"
    usage
    exit 1
  fi
}

# parse and set options
checkopts() {
  OUTPUT_PATH="${BASEPATH}/output"

  if [ -n "$ASCEND_INSTALL_PATH" ]; then
    ASCEND_INSTALL_PATH="$ASCEND_INSTALL_PATH"
  else
    ASCEND_INSTALL_PATH="/usr/local/Ascend/ascend-toolkit/latest"
  fi

  # Process the options
  parsed_args=$(getopt -a -o j:hv -l help,ascend_install_path:,ascend_3rd_lib_path:,output_path:,build_type:,target:,example: -- "$@") || {
    usage
    exit 1
  }

  eval set -- "$parsed_args"

  while true; do
    case "$1" in
      -h | --help)
        usage
        exit 0
        ;;
      -j)
        THREAD_NUM="$2"
        shift 2
        ;;
      --ascend_install_path)
        echo "ASCEND_INSTALL_PATH="$(realpath $2)""
        ASCEND_INSTALL_PATH="$(realpath $2)"
        shift 2
        ;;
      --ascend_3rd_lib_path)
        echo "ASCEND_3RD_LIB_PATH="$(realpath $2)""
        ASCEND_3RD_LIB_PATH="$(realpath $2)"
        shift 2
        ;;
      --output_path)
        OUTPUT_PATH="$(realpath $2)"
        shift 2
        ;;
      --example)
        echo "TEST_SRC="$2""
        check_example "$2" build_type
        TEST_SRC="$2"
        shift 2
        ;;
      --build_type)
        check_build_type "$2" build_type
        echo "CMAKE_BUILD_TYPE="$2""
        CMAKE_BUILD_TYPE="$2"
        shift 2
        ;;
      --target)
        check_target "$2" build_type
        echo "GEN_TARGET="$2""
        GEN_TARGET="$2"
        shift 2
        ;;
      --)
        shift
        break
        ;;
      *)
        echo "Undefined option: $1"
        usage
        exit 1
        ;;
    esac
  done
}

main() {
  cd $SAMPLE_PATH; pwd
  checkopts "$@"
  echo "---------------- Att sample build start ----------------"
  case "$CMAKE_BUILD_TYPE" in
    gen)
      BuildCodeOrData
      ;;
    clean)
      CleanProject
      ;;
    *)
      echo "Invalid build mode: $CMAKE_BUILD_TYPE"
      usage
      exit 1
      ;;
  esac
  echo "---------------- Att sample build finished ----------------"
}

main "$@"