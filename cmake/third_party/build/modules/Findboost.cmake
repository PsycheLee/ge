# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET boost_build)
    return()
endif ()

include(ExternalProject)

if (CMAKE_OPENSOURCE_ENV)
    set(REQ_URL "https://gitcode.com/cann-src-third-party/boost/releases/download/v1.87.0/boost_1_87_0.tar.gz")
else ()
    set(REQ_URL "${CMAKE_THIRD_PARTY_LIB_DIR}/boost")
endif ()

ExternalProject_Add(boost_build
        SOURCE_DIR ${REQ_URL}
        TLS_VERIFY OFF
        CONFIGURE_COMMAND  cd <SOURCE_DIR> && sh bootstrap.sh --prefix=${CMAKE_INSTALL_PREFIX}/boost --with-libraries=headers
        BUILD_COMMAND   cd <SOURCE_DIR> &&  ./b2 headers install
        INSTALL_COMMAND ""
        EXCLUDE_FROM_ALL TRUE
        )