cmake_minimum_required(VERSION 3.5.1)
project(custom_op_sample)

# 依赖AscendC和PyTorch
set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
set(PYTHON_EXECUTABLE python3)
execute_process(
        COMMAND ${PYTHON_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE TORCH_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

# 头文件目录
set(INCLUDE_DIR
        ${ASCEND_PATH}/include
        ${ASCEND_PATH}/include/graph
        ${ASCEND_PATH}/include/register
        ${ASCEND_PATH}/include/external
        ${TORCH_PREFIX}/include
        ${TORCH_PREFIX}/include/torch/csrc/api/include
)

# 源文件
aux_source_directory(${PROJECT_SOURCE_DIR}/src SRC_LIST)

# 编译选项
set(common_compile_options
        -std=c++17
        -Wall
        -D_GLIBCXX_USE_CXX11_ABI=0
)

# 编译libcust_opapi.so（GE入图核心库）
add_library(${PROJECT_NAME} SHARED ${SRC_LIST})
set_target_properties(${PROJECT_NAME} PROPERTIES
        OUTPUT_NAME cust_opapi
)
target_compile_options(${PROJECT_NAME} PRIVATE ${common_compile_options})
target_include_directories(${PROJECT_NAME} PRIVATE ${INCLUDE_DIR})
target_link_directories(${PROJECT_NAME} PRIVATE
        ${ASCEND_PATH}/lib64/
        ${TORCH_PREFIX}/lib
)
target_link_libraries(${PROJECT_NAME} PRIVATE
        -Wl,--no-as-needed
        ascendcl
        lowering
        aicpu_engine
        torch
        torch_cpu
        c10
        -Wl,--as-needed
)

# 生成npu_supported_ops.json（PyTorch版）
function(add_npu_support_target)
    cmake_parse_arguments(NPUSUP "" "TARGET;OPS_INFO_DIR;OUT_DIR" "" ${ARGN})
    set(IN_DIR ${NPUSUP_OPS_INFO_DIR})
    set(OUT_DIR ${NPUSUP_OUT_DIR}/framework/pytorch)

    file(GLOB_RECURSE CODE_FILES "${IN_DIR}/*")
    add_custom_command(
            OUTPUT ${OUT_DIR}/npu_supported_ops.json
            COMMAND mkdir -p ${OUT_DIR}
            COMMAND bash ${CMAKE_SOURCE_DIR}/gen_npu_supported_ops_json.sh ${IN_DIR} ${OUT_DIR}
            DEPENDS ${CODE_FILES} ${CMAKE_SOURCE_DIR}/gen_npu_supported_ops_json.sh
            COMMENT "Generating NPU supported ops JSON (PyTorch) from ${IN_DIR}"
    )
    add_custom_target(${NPUSUP_TARGET} ALL DEPENDS ${OUT_DIR}/npu_supported_ops.json)
endfunction()

# 安装路径
set(CUSTOM_INSTALL_PATH ${CMAKE_SOURCE_DIR}/build_out)
set(OPS_INFO_PATH ${CMAKE_SOURCE_DIR}/src)
add_npu_support_target(
        TARGET npu_supported_ops
        OPS_INFO_DIR ${OPS_INFO_PATH}
        OUT_DIR ${CUSTOM_INSTALL_PATH}
)

# 安装
install(TARGETS ${PROJECT_NAME} DESTINATION ${CUSTOM_INSTALL_PATH})
install(CODE "
    message(STATUS \"===================================================\")
    message(STATUS \"Installation completed!\")
    message(STATUS \"Generated files:\")
    message(STATUS \"  ${CUSTOM_INSTALL_PATH}/framework/pytorch/npu_supported_ops.json\")
    message(STATUS \"  ${CUSTOM_INSTALL_PATH}/libcust_opapi.so\")
    message(STATUS \"Env: export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_INSTALL_PATH}:\$ASCEND_CUSTOM_OPP_PATH\")
")
