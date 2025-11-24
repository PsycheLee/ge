# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (TARGET static_turbojpeg)
    message(STATUS "Package JPEG has been found.")
    return()
endif()

find_package(libjpeg-turbo CONFIG REQUIRED)
set_target_properties(libjpeg-turbo::turbojpeg-static PROPERTIES IMPORTED_GLOBAL TRUE)
add_library(static_turbojpeg ALIAS libjpeg-turbo::turbojpeg-static)
