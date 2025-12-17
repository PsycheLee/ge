# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if (TARGET boost_build)
    return()
endif ()

include(ExternalProject)

set(BOOST_CONFIG "${CMAKE_THIRD_PARTY_LIB_DIR}/boost/lib/cmake/Boost-1.87.0/BoostConfig.cmake") # 编译后的boost路径
set(BOOST_CONFIG_BINARY "${CMAKE_THIRD_PARTY_LIB_DIR}/boost/tools/boost_install/BoostConfig.cmake") # 未编译的boost路径

if(EXISTS ${BOOST_CONFIG})
  message(STATUS "[boost] ${BOOST_CONFIG} found.")
else()
  message(STATUS "[boost] ${BOOST_CONFIG} not found.")
  if(EXISTS ${BOOST_CONFIG_BINARY})
    message(STATUS "[boost] ${BOOST_CONFIG_BINARY} found.")
    ExternalProject_Add(boost_build
                        SOURCE_DIR ${CMAKE_THIRD_PARTY_LIB_DIR}/boost
                        TLS_VERIFY OFF
                        CONFIGURE_COMMAND  cd <SOURCE_DIR> && sh bootstrap.sh --prefix=${CMAKE_THIRD_PARTY_LIB_DIR}/boost --with-libraries=headers
                        BUILD_COMMAND   cd <SOURCE_DIR> &&  ./b2 headers install
                        INSTALL_COMMAND ""
                        EXCLUDE_FROM_ALL TRUE
                        )
  else()
    message(STATUS "[boost] ${BOOST_CONFIG_BINARY} not found, need download.")
    ExternalProject_Add(boost_build
                        URL "https://gitcode.com/cann-src-third-party/boost/releases/download/v1.87.0/boost_1_87_0.tar.gz"
                        SOURCE_DIR ${CMAKE_THIRD_PARTY_LIB_DIR}/boost
                        TLS_VERIFY OFF
                        CONFIGURE_COMMAND  cd <SOURCE_DIR> && sh bootstrap.sh --prefix=${CMAKE_THIRD_PARTY_LIB_DIR}/boost --with-libraries=headers
                        BUILD_COMMAND   cd <SOURCE_DIR> &&  ./b2 headers install
                        INSTALL_COMMAND ""
                        EXCLUDE_FROM_ALL TRUE
                        )
    endif()
endif()