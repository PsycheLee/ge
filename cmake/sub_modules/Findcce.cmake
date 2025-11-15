# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (cce_FOUND)
    message(STATUS "Package cce has been found.")
    return()
endif()

find_path(cce_INCLUDE_DIR
    NAMES aicpu_engine_struct.h
    PATH_SUFFIXES pkg_inc/aicpu
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(cce
    FOUND_VAR
        cce_FOUND
    REQUIRED_VARS
        cce_INCLUDE_DIR
)

if(cce_FOUND)
    include(CMakePrintHelpers)
    message(STATUS "Variables in cce module:")
    cmake_print_variables(cce_INCLUDE_DIR)

    add_library(cce_headers INTERFACE IMPORTED)
    set_target_properties(cce_headers PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${cce_INCLUDE_DIR}"
    )

    include(CMakePrintHelpers)
    cmake_print_properties(TARGETS cce_headers
        PROPERTIES INTERFACE_INCLUDE_DIRECTORIES
    )
endif()

