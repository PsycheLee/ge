cmake_minimum_required(VERSION 3.5.1)
project(ascendc_eager_custom_op)

# 读取Ascend环境变量
set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
if(NOT ASCEND_PATH)
    set(ASCEND_PATH $ENV{ASCEND_ROOT_PATH})
endif()
if(NOT ASCEND_PATH)
    set(ASCEND_PATH "/usr/local/Ascend")
endif()

set(INCLUDE_DIR ${ASCEND_PATH}/include)
aux_source_directory(${PROJECT_SOURCE_DIR}/src SRC_LIST)

# 编译选项
set(common_compile_options
        -std=c++17
        -Wall
        -fPIC
)

set(common_compile_definitions
        _GLIBCXX_USE_CXX11_ABI=0
)

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

# 编译GE自定义算子so
add_library(${PROJECT_NAME} SHARED ${SRC_LIST})
set_target_properties(${PROJECT_NAME} PROPERTIES
        OUTPUT_NAME cust_opapi
        LINKER_LANGUAGE CXX
)

target_compile_options(${PROJECT_NAME} PRIVATE ${common_compile_options})
target_compile_definitions(${PROJECT_NAME} PRIVATE ${common_compile_definitions})

target_include_directories(${PROJECT_NAME} PRIVATE
        ${INCLUDE_DIR}
        ${INCLUDE_DIR}/graph
        ${INCLUDE_DIR}/register
        ${INCLUDE_DIR}/external
)

target_link_directories(${PROJECT_NAME} PRIVATE ${ASCEND_PATH}/lib64/)
target_link_libraries(${PROJECT_NAME} PRIVATE
        -Wl,--no-as-needed
        ascendcl
        lowering
        -Wl,--as-needed
)

# 生成npu_supported_ops.json
function(add_npu_support_target)
    cmake_parse_arguments(NPUSUP "" "TARGET;OPS_INFO_DIR;OUT_DIR" "" ${ARGN})
    set(IN_DIR ${NPUSUP_OPS_INFO_DIR})
    set(OUT_DIR ${NPUSUP_OUT_DIR}/framework/tensorflow)

    file(GLOB_RECURSE CODE_FILES "${IN_DIR}/*")
    add_custom_command(
            OUTPUT ${OUT_DIR}/npu_supported_ops.json
            COMMAND mkdir -p ${OUT_DIR}
            COMMAND bash ${CMAKE_SOURCE_DIR}/gen_npu_supported_ops_json.sh ${IN_DIR} ${OUT_DIR}
            DEPENDS ${CODE_FILES} ${CMAKE_SOURCE_DIR}/gen_npu_supported_ops_json.sh
            COMMENT "Generating NPU supported ops JSON"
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

# 安装so和json
install(
        TARGETS ${PROJECT_NAME}
        DESTINATION ${CUSTOM_INSTALL_PATH}
)

install(CODE "
    message(STATUS \"\")
    message(STATUS \"===================================================\")
    message(STATUS \"Installation completed!\")
    message(STATUS \"Generated files:\")
    message(STATUS \"  ${CUSTOM_INSTALL_PATH}/framework/tensorflow/npu_supported_ops.json\")
    message(STATUS \"  ${CUSTOM_INSTALL_PATH}/libcust_opapi.so\")
    message(STATUS \"Set env: export ASCEND_CUSTOM_OPP_PATH=${CUSTOM_INSTALL_PATH}:\$ASCEND_CUSTOM_OPP_PATH\")
")
