# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (TARGET zlib_bin_build)
    return()
endif()

include(ExternalProject)

if(CANN_PKG)
    set(REQ_URL "${CANN_PKG}/libs/zlib/zlib-v1.2.13.tar.gz")
elseif(ENABLE_GITHUB)
    set(REQ_URL "https://github.com/madler/zlib/archive/refs/tags/v1.2.13.tar.gz")
else()
    set(REQ_URL "https://gitee.com/mirrors/zlib/repository/archive/v1.2.13.tar.gz")
endif()

set(ZLIB_C_FLAGS "-fPIC -fexceptions -O2")
set(ZLIB_INSTALL_DIR ${CMAKE_INSTALL_PREFIX}/zlib)
set(ZLIB_INCLUDE_DIR ${ZLIB_INSTALL_DIR}/include)
set(ZLIB_LIB_DIR     ${ZLIB_INSTALL_DIR}/lib)

# ------------ ExternalProject 编译 zlib + minizip -----------------
ExternalProject_Add(zlib_bin_build
        URL ${REQ_URL}
        # 构建 zlib 部分
        CONFIGURE_COMMAND
            ${CMAKE_COMMAND}
                -DCMAKE_INSTALL_PREFIX=${ZLIB_INSTALL_DIR}
                -DCMAKE_POSITION_INDEPENDENT_CODE=ON
                -DCMAKE_C_FLAGS=${ZLIB_C_FLAGS}
                -DCMAKE_POLICY_VERSION_MINIMUM=3.5
                <SOURCE_DIR>

        BUILD_COMMAND $(MAKE)

        INSTALL_COMMAND
        $(MAKE) install && echo "Install zlib OK"
        # minizip 依赖 zlib，因此在 zlib 之后构建
        && ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/contrib/minizip <BINARY_DIR>/minizip
        && cd <BINARY_DIR>/minizip
        # -DUNZ_MAXFILENAMEINZIP 4096，默认值时256偏短
        && ${CMAKE_C_COMPILER} -fPIC -fexceptions -O2 -c -I<SOURCE_DIR> ioapi.c unzip.c zip.c
        && ${CMAKE_AR} rcs libminizip.a ioapi.o unzip.o zip.o
        && ${CMAKE_COMMAND} -E make_directory ${ZLIB_LIB_DIR}
        && ${CMAKE_COMMAND} -E copy libminizip.a ${ZLIB_LIB_DIR}
        && ${CMAKE_COMMAND} -E make_directory ${ZLIB_INCLUDE_DIR}/minizip
        && ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/contrib/minizip/zip.h ${ZLIB_INCLUDE_DIR}/minizip
        && ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/contrib/minizip/unzip.h ${ZLIB_INCLUDE_DIR}/minizip
        && ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/contrib/minizip/ioapi.h ${ZLIB_INCLUDE_DIR}/minizip

        EXCLUDE_FROM_ALL TRUE
)
message(STATUS "zlib and minizip will be installed to: ${ZLIB_INSTALL_DIR}")
