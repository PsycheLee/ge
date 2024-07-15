# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (Boost_FOUND)
    message(STATUS "Package boost has been found.")
    return()
endif()

find_path(BOOST_INCLUDE
    NAMES boost/chrono.hpp
    NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_FIND_ROOT_PATH)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(boost
    FOUND_VAR
        Boost_FOUND
    REQUIRED_VARS
        BOOST_INCLUDE
    )

if(Boost_FOUND)
    set(Boost_INCLUDE_DIRS ${BOOST_INCLUDE})

    set_target_properties(boost PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${BOOST_INCLUDE}")
endif()
