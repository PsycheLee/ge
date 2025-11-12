# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET cares_build)
    return()
endif()

include(ExternalProject)

if (CMAKE_OPENSOURCE_ENV)
    set(REQ_URL "https://gitee.com/mirrors/c-ares/repository/archive/cares-1_19_1.tar.gz")
else ()
    set(REQ_URL "${CMAKE_THIRD_PARTY_LIB_DIR}/c-ares/c-ares-1.19.1.tar.gz")
endif ()

ExternalProject_Add(cares_build
                    URL ${REQ_URL}
                    CONFIGURE_COMMAND ""
                    BUILD_COMMAND ""
                    INSTALL_COMMAND ""
                    EXCLUDE_FROM_ALL TRUE
                    DWONLOAD_NO_PROGRESS TRUE
)
