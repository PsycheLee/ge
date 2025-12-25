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

script_path="$( cd "$(dirname "$BASH_SOURCE")" ; pwd -P )"

function build()
{
  user_kernel="$(arch)"
  if [[ ${target_kernel} = "x86" ]] || [[ ${target_kernel} = "X86" ]];then
    target_compiler="g++"
    target_kernel="x86"
  else
    if [[ ${user_kernel} == "x86_64" ]];then
      target_compiler="aarch64-linux-gnu-g++"
      target_kernel="arm"
    else
      target_compiler="g++"
      target_kernel="arm"
    fi
  fi
  if [ -d ${script_path}/../build/intermediates/host ];then
    rm -rf ${script_path}/../build/intermediates/host
  fi
    
  mkdir -p ${script_path}/../build/intermediates/host
  cd ${script_path}/../build/intermediates/host

  # Start compiling
  cmake ../../../src -DCMAKE_CXX_COMPILER=${target_compiler} -DCMAKE_SKIP_RPATH=TRUE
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

function target_kernel_func()
{
  declare -i CHOICE_TIMES=0
  while [[ ${target_kernel}"X" = "X" ]]
  do
    # three times choice 
    [[ ${CHOICE_TIMES} -ge 3 ]] && break || ((CHOICE_TIMES++))
    read -p "please input target_kernel? [arm/x86]:" target_kernel
    if [ ${target_kernel}"z" = "armz" ] || [ ${target_kernel}"z" = "Armz" ] || [ ${target_kernel}"z" = "x86z" ] || [ ${target_kernel}"z" = "X86z" ]; then
      echo "[INFO] input is normal, start preparation."
    else
      echo "[WARNING] The ${CHOICE_TIMES}th parameter input error!"
      target_kernel=""
    fi
  done
  if [ ${target_kernel}"z" = "z" ];then
    echo "[ERROR] target_kernel entered incorrectly three times, please input arm/x86!"
    return 1
  else
    return 0
  fi
}
function main()
{
  echo "[INFO] Sample preparation"

  target_kernel_func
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

