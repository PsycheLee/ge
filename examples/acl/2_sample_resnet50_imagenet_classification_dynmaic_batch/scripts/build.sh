#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -o pipefail

SCRIPT_PATH="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

function build()
{
  USER_KERNEL="$(arch)"
  if [[ ${TARGET_KERNEL} = "x86" ]] || [[ ${TARGET_KERNEL} = "X86" ]];then
    TARGET_COMPILER="g++"
    TARGET_KERNEL="x86"
  else
    if [[ ${USER_KERNEL} == "x86_64" ]];then
      TARGET_COMPILER="aarch64-linux-gnu-g++"
      TARGET_KERNEL="arm"
    else
      TARGET_COMPILER="g++"
      TARGET_KERNEL="arm"
    fi
  fi
  if [ -d ${SCRIPT_PATH}/../build/intermediates/host ];then
    rm -rf ${SCRIPT_PATH}/../build/intermediates/host
  fi
    
  mkdir -p ${SCRIPT_PATH}/../build/intermediates/host
  cd ${SCRIPT_PATH}/../build/intermediates/host

  # Start compiling
  cmake ../../../src -DCMAKE_CXX_COMPILER=${TARGET_COMPILER} -DCMAKE_SKIP_RPATH=TRUE
  if [ $? -ne 0 ];then
    echo "[ERROR] cmake error, Please check your environment!"
    return 1
  fi
  make
  if [ $? -ne 0 ];then
    echo "[ERROR] build failed, Please check your environment!"
    return 1
  fi
  cd - > /dev/null
}

function target_kernel()
{
  declare -i CHOICE_TIMES=0
  while [[ ${TARGET_KERNEL}"X" = "X" ]]
  do
    # three times choice 
    [[ ${CHOICE_TIMES} -ge 3 ]] && break || ((CHOICE_TIMES++))
    read -p "please input TARGET_KERNEL? [arm/x86]:" TARGET_KERNEL
    if [ ${TARGET_KERNEL}"z" = "armz" ] || [ ${TARGET_KERNEL}"z" = "Armz" ] || [ ${TARGET_KERNEL}"z" = "x86z" ] || [ ${TARGET_KERNEL}"z" = "X86z" ]; then
      echo "[INFO] input is normal, start preparation."
    else
      echo "[WARNING] The ${CHOICE_TIMES}th parameter input error!"
      TARGET_KERNEL=""
    fi
  done
  if [ ${TARGET_KERNEL}"z" = "z" ];then
    echo "[ERROR] TARGET_KERNEL entered incorrectly three times, please input arm/x86!"
    return 1
  else
    return 0
  fi
}
function main()
{
  echo "[INFO] Sample preparation"

  target_kernel
  if [ $? -ne 0 ];then
    return 1
  fi
    
  build
  if [ $? -ne 0 ];then
    return 1
  fi
    
  echo "[INFO] Sample preparation is complete"
}
main

