#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -e

if [ -z "$BASEPATH" ]; then
  BASEPATH=$(cd "$(dirname $0)"; pwd)
fi

THIRD_PARTY_CMAKE_DIR="cmake/third_party" # cmake 入口脚本路径
BUILD_RELATIVE_PATH="build/third_party" # 编译路径
BUILD_PATH="${BASEPATH}/${BUILD_RELATIVE_PATH}"

# 默认值
THIRD_PARTY_LIB_DIR="${BASEPATH}/output/third_party"
THREAD_NUM=$(grep -c ^processor /proc/cpuinfo)
BUILD_COMPONENT=""
ENABLE_BUILD_DEVICE=""
USE_CXX11_ABI=""
CMAKE_TOOLCHAIN_FILE=""
VERBOSE=""
FORCE_REBUILD=""

# 显示用法信息
show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Build third-party libraries for GE (Graph Engine) project.

Optional Options:

Optional Options:
  --cann_3rd_lib_path=<path>    Installation directory for third-party libraries
                                (also accepts: -cann-3rd-lib-path=<path>, -cann_3rd_lib_path=<path>)
                                Default: ./output/third_party (relative to script location)
                                Supports both relative and absolute paths

  -j<n>                         Number of parallel compilation threads (default: 8)
                                (also accepts: --j<n>, -jn, --jn)
  --module=<name>               Module(s) to build (default: all)
                                (also accepts: -module=<name>)
                                Available modules:
                                  Single modules:
                                    zlib                 - zlib library
                                    ascend_protobuf      - Ascend protobuf shared library
                                    ascend_protobuf_static - Ascend protobuf static library
                                    grpc                 - gRPC library
                                    json                 - JSON library (nlohmann/json)
                                    openssl              - OpenSSL library
                                    protobuf_static      - Protobuf static library
                                    protoc               - Protoc compiler
                                    protoc_grpc          - Protoc grpc plugin
                                    zlib_bin             - zlib binary (with minizip)
                                    boost                - Boost headers library
                                    symengine            - Symengine library
                                    benchmark            - Google Benchmark library
                                    gtest                - Google Test library

                                  Combined modules:
                                    all                  - Build all third-party libraries
                                    ge_compiler          - Build for GE compiler component
                                                          (ascend_protobuf, json, openssl, protoc,
                                                           boost, symengine, zlib_bin)
                                    ge_executor          - Build for GE executor component
                                                          (ascend_protobuf, ascend_protobuf_static,
                                                           grpc, json, protobuf_static, protoc,
                                                           protoc_grpc, boost, symengine, zlib_bin)
                                    dflow                - Build for dflow component
                                                          (all except benchmark and gtest)
                                    llt                  - Build for LLT testing
                                                          (all libraries, same as 'all')

Notes:
  - When building a single module (e.g., --module=json), ONLY that module will be force rebuilt
    even if it already exists. Dependencies will NOT be force rebuilt (if they exist, they will
    be skipped). The existing installation of the target module will be cleaned before rebuilding.
  - When building combined modules (all, ge_compiler, ge_executor, dflow, llt), existing
    installations will be skipped by default. Use --force to rebuild all modules.
  - If --cann_3rd_lib_path is not specified, defaults to ./output/third_party
  - Relative paths are resolved relative to the script location
  - The target directory will be created automatically if it doesn't exist
  - Dependencies are automatically handled when building specific modules
  - All paths can be absolute or relative to the script directory
  - Module names are case-sensitive
  - All parameters support both single dash (-) and double dash (--) prefixes
    (e.g., -j32, --j32, -module=json, --module=json are all valid)

  --enable-build-device=<val>   Enable building for device (true/false)
                                (also accepts: -enable-build-device=<val>, -enable_build_device=<val>)
  --use-cxx11-abi=<val>         Use CXX11 ABI (0/1, default: 0)
                                (also accepts: -use-cxx11-abi=<val>, -use_cxx11_abi=<val>)
  --toolchain=<file>            Path to CMake toolchain file for cross-compilation
                                (also accepts: -toolchain=<file>)
  -v, --verbose                 Enable verbose output
                                (also accepts: -verbose, --v)
  --force                       Force rebuild all modules, even if they already exist
                                (also accepts: -force)
                                (only applies to combined modules like all, ge_compiler, etc.)

Examples:
  # Build all libraries with 32 threads (using default path: ./output/third_party)
  $0 -j32 --module=all
  # Equivalent to:
  $0 --cann_3rd_lib_path=./output/third_party -j32 --module=all

  # Use custom absolute path
  $0 --cann_3rd_lib_path=/path/to/lib -j32 --module=all
  # All of these are equivalent:
  $0 -cann-3rd-lib-path=/path/to/lib --j32 -module=all
  $0 --cann_3rd_lib_path=/path/to/lib -j32 --module=all
  $0 --cann_3rd_lib_path=/path/to/lib --j32 --module=all

  # Use custom relative path (relative to script location)
  $0 --cann_3rd_lib_path=../my_libs -j32 --module=json
  # This will resolve to: <script_location>/../my_libs

  # Build only json library (using default path)
  $0 --module=json
  # Also valid:
  $0 -module=json

  # Build for GE compiler component
  $0 -j16 --module=ge_compiler
  # Also valid:
  $0 --j16 -module=ge_compiler

  # Build with verbose output
  $0 -j32 --module=ge_executor -v
  # Also valid:
  $0 -j32 --module=ge_executor --verbose

  # Cross-compile for ARM64 with toolchain
  $0 --toolchain=/path/to/toolchain.cmake --module=grpc
  # Also valid:
  $0 -toolchain=/path/to/toolchain.cmake -module=grpc

  # Force rebuild all modules
  $0 --module=all --force
  # Also valid:
  $0 -module=all -force

Notes:
  - Dependencies are automatically handled when building specific modules
  - All paths can be absolute or relative to the current directory
  - Module names are case-sensitive
  - If --cann_3rd_lib_path is not specified, defaults to ./output/third_party
  - Relative paths are resolved relative to the script location
  - The target directory will be created automatically if it doesn't exist
  - All parameters support both single dash (-) and double dash (--) prefixes

Module Dependencies:
  When building a module, its dependencies are automatically built if needed:

  Basic libraries (no dependencies):
    - zlib, json, openssl, boost, benchmark, gtest

  Single-level dependencies:
    - symengine                depends on: boost
    - ascend_protobuf          depends on: abseil
    - ascend_protobuf_static   depends on: abseil
    - protobuf_static          depends on: abseil
    - protoc                   depends on: abseil
    - zlib_bin                 depends on: (none, compiles zlib)

  Complex dependencies:
    - protoc_grpc              depends on: abseil, protobuf_static, cares, re2
    - grpc                     depends on: abseil, protobuf_static, cares, re2,
                                         zlib_bin, openssl

  Example:
    Building --module=grpc will automatically ensure all dependencies
    (abseil, protobuf_static, cares, re2, zlib_bin, openssl) are available.

EOF
}

# 解析参数
# 兼容旧的位置参数格式：如果第一个参数不是选项格式，则按旧格式处理
# 旧格式：$0 <cann_3rd_lib_path> [thread_num] [module]
if [[ $# -gt 0 ]] && [[ ! "$1" =~ ^- ]] && [[ ! "$1" =~ ^= ]]; then
    # 旧格式：位置参数
    THIRD_PARTY_LIB_DIR="$1"
    shift

    if [[ $# -gt 0 ]] && [[ ! "$1" =~ ^- ]] && [[ ! "$1" =~ ^= ]]; then
        # 检查是否是数字（线程数）
        if [[ "$1" =~ ^[0-9]+$ ]]; then
            THREAD_NUM="$1"
            shift
        fi
    fi

    if [[ $# -gt 0 ]] && [[ ! "$1" =~ ^- ]] && [[ ! "$1" =~ ^= ]]; then
        BUILD_COMPONENT="$1"
        shift
    fi

    # 处理剩余的新格式参数
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -j*|--j*)
                THREAD_NUM="${1#*-j}"
                shift
                ;;
            -module=*|--module=*)
                BUILD_COMPONENT="${1#*=}"
                shift
                ;;
            -enable-build-device=*|--enable-build-device=*|-enable_build_device=*|--enable_build_device=*)
                ENABLE_BUILD_DEVICE="${1#*=}"
                shift
                ;;
            -use-cxx11-abi=*|--use-cxx11-abi=*|-use_cxx11_abi=*|--use_cxx11_abi=*)
                USE_CXX11_ABI="${1#*=}"
                shift
                ;;
            -toolchain=*|--toolchain=*)
                CMAKE_TOOLCHAIN_FILE="${1#*=}"
                shift
                ;;
            -force|--force)
                FORCE_REBUILD="true"
                shift
                ;;
            -v|-verbose|--verbose|--v)
                VERBOSE="VERBOSE=1"
                shift
                ;;
            *)
                echo "Warning: Ignoring unknown option '$1' in legacy mode"
                shift
                ;;
        esac
    done
else
    # 新格式：选项参数
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --help|-h)
                show_usage
                exit 0
                ;;
            -cann-3rd-lib-path=*|--cann-3rd-lib-path=*|-cann_3rd_lib_path=*|--cann_3rd_lib_path=*)
                THIRD_PARTY_LIB_DIR="${1#*=}"
                shift
                ;;
            -j*|--j*)
                THREAD_NUM="${1#*-j}"
                shift
                ;;
            -module=*|--module=*)
                BUILD_COMPONENT="${1#*=}"
                shift
                ;;
            -enable-build-device=*|--enable-build-device=*|-enable_build_device=*|--enable_build_device=*)
                ENABLE_BUILD_DEVICE="${1#*=}"
                shift
                ;;
            -use-cxx11-abi=*|--use-cxx11-abi=*|-use_cxx11_abi=*|--use_cxx11_abi=*)
                USE_CXX11_ABI="${1#*=}"
                shift
                ;;
            -toolchain=*|--toolchain=*)
                CMAKE_TOOLCHAIN_FILE="${1#*=}"
                shift
                ;;
            -force|--force)
                FORCE_REBUILD="true"
                shift
                ;;
            -v|-verbose|--verbose|--v)
                VERBOSE="VERBOSE=1"
                shift
                ;;
            *)
            echo "Error: Unknown option '$1'"
            echo "Run '$0 --help' for usage information"
            exit 1
            ;;
        esac
    done
fi

# 处理 THIRD_PARTY_LIB_DIR：转换为绝对路径
if [ -n "$THIRD_PARTY_LIB_DIR" ]; then
    # 如果是相对路径，转换为相对于 BASEPATH 的绝对路径
    case "$THIRD_PARTY_LIB_DIR" in
        /*)
            # 已经是绝对路径，直接使用
            :
            ;;
        *)
            # 相对路径，简单拼接
            THIRD_PARTY_LIB_DIR="${BASEPATH}/${THIRD_PARTY_LIB_DIR}"
            ;;
    esac
else
    # 使用默认值
    THIRD_PARTY_LIB_DIR="${BASEPATH}/output/third_party"
fi

# 显示将要使用的路径（创建之前）
echo "Third party library will be installed to: ${THIRD_PARTY_LIB_DIR}"

# 创建目录（如果不存在）
if [ ! -d "${THIRD_PARTY_LIB_DIR}" ]; then
    echo "Creating third party library directory: ${THIRD_PARTY_LIB_DIR}"
    mkdir -p "${THIRD_PARTY_LIB_DIR}"
fi

# 显示参数信息
echo "========================================="
echo "Third Party Build Configuration"
echo "========================================="
echo "Installation Path: ${THIRD_PARTY_LIB_DIR}"
echo "Thread Count:      ${THREAD_NUM}"
echo "Build Module:      ${BUILD_COMPONENT:-all}"
echo "Enable Device:     ${ENABLE_BUILD_DEVICE:-false}"
echo "Use CXX11 ABI:     ${USE_CXX11_ABI:-0}"
echo "Toolchain:         ${CMAKE_TOOLCHAIN_FILE:-<default>}"
echo "Force Rebuild:     ${FORCE_REBUILD:-<false>}"
echo "Verbose:           ${VERBOSE:-<disabled>}"
echo "========================================="

if [ -n "${CMAKE_TOOLCHAIN_FILE}" ]; then
  export LLVM_PATH="${BASEPATH}/../build/bin/os/pegasus_llvm_libs/pegasus_llvm_x86_ubuntu_22_04_adk/hcc_arm64le_llvm/bin"
  echo "[MDC compile] Set LLVM_PATH to ${LLVM_PATH}"
fi

# build start
cmake_generate_make() {
  local build_path="$1"
  local cmake_args="$2"
  mkdir -pv "${build_path}"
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
  mkdir -p "${THIRD_PARTY_LIB_DIR}"
  cd "${BASEPATH}"
  bash scripts/prepare_third_party.sh ${THIRD_PARTY_LIB_DIR}
  if [ 0 -ne $? ]; then
    echo "prepare third party failed."
    exit 1
  fi
  CMAKE_ARGS="-D CMAKE_THIRD_PARTY_LIB_DIR=${THIRD_PARTY_LIB_DIR} \
              -D CMAKE_POLICY_VERSION_MINIMUM=3.5 \
              -D CMAKE_BUILD_COMPONENT=${BUILD_COMPONENT} \
              -D ENABLE_BUILD_DEVICE=${ENABLE_BUILD_DEVICE} \
              -D USE_CXX11_ABI=${USE_CXX11_ABI} \
              -D LLVM_PATH=${LLVM_PATH} \
              -D CMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE} \
              -D FORCE_REBUILD=${FORCE_REBUILD}"
  echo "CMAKE_ARGS is: $CMAKE_ARGS"
  # make clean
  [ -d "${BUILD_PATH}" ] && rm -rf "${BUILD_PATH}"
  cmake_generate_make "${BUILD_PATH}" "${CMAKE_ARGS}"
  make ${VERBOSE} select_targets -j${THREAD_NUM} && make install
}

main() {
  cd "${BASEPATH}"
  build_third_party || { echo "third_party package build failed."; exit 1; }
  echo "---------------- third_party package build finished ----------------"
}

main "$@"