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

if (CMAKE_OPENSOURCE_ENV)
    set(REQ_URL "https://gitee.com/mirrors/JSON-for-Modern-CPP/repository/archive/v3.11.3.zip")
else ()
    set(REQ_URL "${CMAKE_THIRD_PARTY_LIB_DIR}/json")
endif ()

ExternalProject_Add(json_build
                    SOURCE_DIR ${REQ_URL}
                    CONFIGURE_COMMAND ${CMAKE_COMMAND}
                        -DJSON_MultipleHeaders=ON
                        -DJSON_BuildTests=OFF
                        -DBUILD_SHARED_LIBS=OFF
                        -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}/json
                        <SOURCE_DIR>
                    EXCLUDE_FROM_ALL TRUE
)
