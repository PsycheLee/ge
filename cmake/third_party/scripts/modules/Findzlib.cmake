# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (zlib_FOUND)
    message(STATUS "Package zlib has been found.")
    return()
endif()

find_path(ZLIB_INCLUDE
    NAMES zlib.h
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)
find_library(ZLIB_LIBRARY
    NAMES libz.a
    PATH_SUFFIXES lib lib64
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(zlib
    FOUND_VAR
        zlib_FOUND
    REQUIRED_VARS
        ZLIB_INCLUDE
        ZLIB_LIBRARY
    )

if(zlib_FOUND)
    set(ZLIB_INCLUDE_DIR ${ZLIB_INCLUDE})

    add_library(zlib_static STATIC IMPORTED)
    set_target_properties(zlib_static PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${ZLIB_INCLUDE}"
        IMPORTED_LOCATION             "${ZLIB_LIBRARY}"
        )
endif()
