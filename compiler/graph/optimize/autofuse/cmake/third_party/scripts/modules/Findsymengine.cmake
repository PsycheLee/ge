# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (symengine_FOUND)
    message(STATUS "Package boost has been found.")
    return()
endif()

find_path(symengine_INCLUDE
    NAMES symengine/symengine_rcp.h
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

find_library(symengine_LIBRARY
        NAMES libsymengine.so.0.10.1
        PATH_SUFFIXES lib
        NO_CMAKE_SYSTEM_PATH
        NO_CMAKE_FIND_ROOT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(symengine
    FOUND_VAR
        symengine_FOUND
    REQUIRED_VARS
        SYMENGINE_INCLUDE
        symengine_LIBRARY
    )

if(symengine_FOUND)
    set(Symengine_INCLUDE_DIRS ${SYMENGINE_INCLUDE})

    add_library(Symengine_shared STATIC IMPORTED)
    set_target_properties(Symengine_shared PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${SYMENGINE_INCLUDE}"
            IMPORTED_LOCATION             "${symengine_LIBRARY}"
            )
endif()
