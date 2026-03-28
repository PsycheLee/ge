# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# load_dev_env.cmake
# 存在`.dev_env`文件说明是蓝区开发环境，并且调用了`prepare_dev_env.sh`完成了开发环境准备
# 除了设置好`.dev_env`中有的环境变量外，还会设置其他几个蓝区开发的必要变量
#
# 用法: include(cmake/load_dev_env.cmake)

if(_LOAD_DEV_ENV_INCLUDED)
    return()
endif()
set(_LOAD_DEV_ENV_INCLUDED TRUE)

if(NOT EXISTS "${CMAKE_SOURCE_DIR}/.dev_env")
    return()
endif()

set(ENABLE_OPEN_SRC True)

file(STRINGS "${CMAKE_SOURCE_DIR}/.dev_env" _DEV_ENV_LINES)
foreach(_line IN LISTS _DEV_ENV_LINES)
    string(STRIP "${_line}" _line)
    if(_line MATCHES "^([^=]+)=(.*)$")
        string(STRIP "${CMAKE_MATCH_1}" _var_name)
        string(STRIP "${CMAKE_MATCH_2}" _var_value)
        set(${_var_name} ${_var_value})
    endif()
endforeach()

set(ASCEND_INSTALL_PATH "${ASCEND_INSTALL_PATH}/latest")
