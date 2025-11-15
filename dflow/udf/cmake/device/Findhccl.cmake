# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET hccl_headers)
    message(STATUS "target hccl_headers has been found.")
    return()
endif()

find_path(hccl_INCLUDE_DIR
    NAMES hccl/base.h
    PATH_SUFFIXES
        pkg_inc
        include/experiment
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

message(STATUS "udf hccl_INCLUDE_DIR=${hccl_INCLUDE_DIR}, CMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}.")

if (hccl_INCLUDE_DIR)
    include(CMakePrintHelpers)
    message(STATUS "Variables in hccl module:")
    cmake_print_variables(hccl_INCLUDE_DIR)

    add_library(hccl_headers INTERFACE IMPORTED)
    set_target_properties(hccl_headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${hccl_INCLUDE_DIR};${hccl_INCLUDE_DIR}/hccl;${hccl_INCLUDE_DIR}/hccl/external;${hccl_INCLUDE_DIR}/hccl/external/hccl"
    )

    include(CMakePrintHelpers)
    cmake_print_properties(TARGETS hccl_headers
        PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
    )
endif()

# Cleanup temporary variables.
set(hccl_INCLUDE_DIR)
