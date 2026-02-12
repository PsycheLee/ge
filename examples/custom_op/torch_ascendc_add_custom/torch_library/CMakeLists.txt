 # ----------------------------------------------------------------------------------------------------------
 # Copyright (c) 2025 Huawei Technologies Co., Ltd.
 # This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 # CANN Open Software License Agreement Version 2.0 (the "License").
 # Please refer to the License for details. You may not use this file except in compliance with the License.
 # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 # See LICENSE in the root of the software repository for the full text of the License.
 # ----------------------------------------------------------------------------------------------------------


cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(kernel_samples LANGUAGES ASC CXX)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# 校验ASCEND_HOME_PATH环境变量
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
set(ENV{ASCEND_HOME_PATH} /usr/local/Ascend)
message(WARNING "ASCEND_HOME_PATH not set, use default: $ENV{ASCEND_HOME_PATH}")
endif()

execute_process(
   COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
   OUTPUT_STRIP_TRAILING_WHITESPACE
   OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
   COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
   OUTPUT_STRIP_TRAILING_WHITESPACE
   OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

add_library(ascendc_ops SHARED
   add_custom.asc
)

target_include_directories(ascendc_ops PRIVATE
   ${TORCH_INCLUDE_DIRS}
   ${TORCH_NPU_INCLUDE_DIRS}
   $ENV{ASCEND_HOME_PATH}/include
   $ENV{ASCEND_HOME_PATH}/include/ascendc
)

target_link_libraries(ascendc_ops PRIVATE
   torch_npu
   Python3::Python
   ${TORCH_LIBRARIES}
   $ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so
)

target_link_directories(ascendc_ops PRIVATE
   ${TORCH_NPU_LIBRARIES}
   $ENV{ASCEND_HOME_PATH}/lib64
)

target_compile_options(ascendc_ops PRIVATE
   ${TORCH_CXX_FLAGS}
   -std=c++17
   -D_GLIBCXX_USE_CXX11_ABI=0
   $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
   $<$<COMPILE_LANGUAGE:ASC>:--aicore-compile-only>
}

# 输出库命名固定
set_target_properties(ascendc_ops PROPERTIES
   OUTPUT_NAME "ascendc_ops"
   PREFIX "lib"
   SUFFIX ".so"
)

# 安装路径
install(TARGETS ascendc_ops DESTINATION ${CMAKE_CURRENT_BINARY_DIR})