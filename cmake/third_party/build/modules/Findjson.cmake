# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET json_build)
    return()
endif ()

include(ExternalProject)

find_path(JSON_INCLUDE
    NAMES nlohmann/json.hpp
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

if(JSON_INCLUDE)
    set(json_FOUND TRUE)
else()
    set(json_FOUND FALSE)
endif()

if(json_FOUND)
    message(STATUS "[json] json found.")
else()
    message(STATUS "[json] json not found, downloading..")
    set(REQ_URL "https://gitcode.com/cann-src-third-party/json/releases/download/v3.11.3/json-3.11.3.tar.gz")
    ExternalProject_Add(json_build
                        URL ${REQ_URL}
                        DOWNLOAD_DIR ${CMAKE_THIRD_PARTY_LIB_DIR}/json
                        TLS_VERIFY OFF
                        CONFIGURE_COMMAND ${CMAKE_COMMAND}
                            -DJSON_MultipleHeaders=ON
                            -DJSON_BuildTests=OFF
                            -DBUILD_SHARED_LIBS=OFF
                            -DCMAKE_INSTALL_PREFIX=${CMAKE_THIRD_PARTY_LIB_DIR}/json
                            <SOURCE_DIR>
                        EXCLUDE_FROM_ALL TRUE
                        )
endif()