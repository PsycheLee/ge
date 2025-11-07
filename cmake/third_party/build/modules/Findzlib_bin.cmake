# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET zlib_bin_build)
    return()
endif()

include(ExternalProject)

if (CMAKE_OPENSOURCE_ENV)
    set(REQ_URL "https://gitee.com/mirrors/zlib/repository/archive/v1.2.13.tar.gz")
else ()
    set(REQ_URL "${CMAKE_THIRD_PARTY_LIB_DIR}/zlib/zlib-1.2.13.tar.xz")
endif ()

set(ZLIB_C_FLAGS "-fPIC -fexceptions -O2")

ExternalProject_Add(zlib_bin_build
                    URL ${REQ_URL}
                    CONFIGURE_COMMAND ${CMAKE_COMMAND}
                        -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}/zlib
                        -DCMAKE_C_FLAGS=${ZLIB_C_FLAGS}
                        <SOURCE_DIR>
                    BUILD_COMMAND $(MAKE)
                    EXCLUDE_FROM_ALL TRUE
)
