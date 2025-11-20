# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET symengine_build)
    return()
endif ()

include(ExternalProject)

if (CMAKE_OPENSOURCE_ENV)
    set(REQ_URL "https://gitcode.com/cann-src-third-party/symengine/releases/download/v0.12.0/symengine-0.12.0.zip")
else ()
    set(REQ_URL "${CMAKE_THIRD_PARTY_LIB_DIR}/symengine")
endif ()

set(SYMENGINE_CXXFLAGS "-O2 -fPIC -fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack -s -D_FORTIFY_SOURCE=2 -Wno-maybe-uninitialized -Wno-unused-parameter -D_GLIBCXX_USE_CXX11_ABI=0 -Wl,-Bsymbolic")

ExternalProject_Add(symengine_build
        SOURCE_DIR ${REQ_URL}
        TLS_VERIFY OFF
        PATCH_COMMAND patch -p1 < ${CMAKE_CURRENT_LIST_DIR}/patch/symengine_add_mod.patch
        CONFIGURE_COMMAND ${CMAKE_COMMAND}
            -DINTEGER_CLASS:STRING=boostmp
            -DBUILD_SHARED_LIBS:BOOL=OFF
            -DBOOST_ROOT=${CMAKE_INSTALL_PREFIX}/boost
            -DBUILD_TESTS=off
            -DCMAKE_CXX_STANDARD=17
            -DWITH_SYMENGINE_THREAD_SAFE:BOOL=ON
            -DCMAKE_CXX_EXTENSIONS=OFF
            -DCMAKE_CXX_FLAGS=${SYMENGINE_CXXFLAGS}
            -DCMAKE_C_COMPILER_LAUNCHER=${CCACHE_PROGRAM}
            -DCMAKE_CXX_COMPILER_LAUNCHER=${CCACHE_PROGRAM}
            -DCMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX}/symengine
             <SOURCE_DIR>
        BUILD_COMMAND $(MAKE)
        INSTALL_COMMAND $(MAKE) install
        EXCLUDE_FROM_ALL TRUE
        )
add_dependencies(symengine_build boost_build)