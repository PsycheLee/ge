# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET datagw_headers)
    message(STATUS "Package datagw_headers has been found.")
    return()
endif()

find_path(datagw_INCLUDE_DIR
        NAMES aicpu/aicpu_schedule/aicpusd_info.h
        PATH_SUFFIXES
        pkg_inc/
        NO_CMAKE_SYSTEM_PATH
        NO_CMAKE_FIND_ROOT_PATH)

if(datagw_INCLUDE_DIR)
    include(CMakePrintHelpers)
    message(STATUS "Variables in datagw module:")
    cmake_print_variables(datagw_INCLUDE_DIR)

    add_library(datagw_headers INTERFACE IMPORTED)
    set_target_properties(datagw_headers PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${datagw_INCLUDE_DIR};${datagw_INCLUDE_DIR}/aicpu;"
    )

    include(CMakePrintHelpers)
    cmake_print_properties(TARGETS datagw_headers
            PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
    )
endif()

# Cleanup temporary variables.
set(datagw_INCLUDE_DIR)