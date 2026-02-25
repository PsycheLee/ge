cmake_minimum_required(VERSION 3.5.1)
find_package(ASC REQUIRED)
project(ascendc_add_custom LANGUAGES ASC CXX)

set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
set(INCLUDE_DIR ${ASCEND_PATH}/include)

set(common_compile_options
        -std=c++17
        -Wall
)

set(common_compile_definitions
        _GLIBCXX_USE_CXX11_ABI=0
)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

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

add_library(${PROJECT_NAME} SHARED
    add_custom_kernel/add_custom.asc
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${INCLUDE_DIR}
    ${INCLUDE_DIR}/graph
    ${INCLUDE_DIR}/register
    ${INCLUDE_DIR}/external
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    torch_npu
    Python3::Python
)

target_link_directories(${PROJECT_NAME} PRIVATE
    ${TORCH_NPU_LIBRARIES}
)

target_compile_options(${PROJECT_NAME} PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)