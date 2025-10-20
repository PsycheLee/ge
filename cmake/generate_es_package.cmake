# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# ======================================================================================================================
# 函数名: generate_es_package
#
# 功能描述:
#   为指定的算子分包生成 Eager Style (ES) API 的完整产物，包括：
#   - C/C++ 接口的头文件和实现
#   - Python 接口文件
#   - 编译后的动态库 (.so)
#   - Python wheel 包 (.whl)
#   并将产物按类型分类存放到指定目录结构中
#
# 参数说明:
#   PACKAGE_NAME       - [必需] 分包名称，对应 gen_esb 的 --module_name 参数
#                        示例: "math", "nn", "cv"
#                        影响的命名:
#                        - 动态库: libeager_style_generated_<PACKAGE_NAME>.so
#                        - Python包: es_generated_<PACKAGE_NAME>
#                        - 聚合文件: es_<PACKAGE_NAME>_ops.h/es_<PACKAGE_NAME>_ops_c.h/es_<PACKAGE_NAME>_ops.py
#
#   OPP_PROTO_TARGET   - [可选] 算子原型库的 CMake target 名称
#                        示例: opgraph_math, opgraph_nn, stub_geir_ops
#                        用途: 确保在代码生成前算子原型库已构建完成
#                        说明: 如果不提供或 target 不存在，将跳过依赖添加
#
#   OPP_PROTO_LIB_PATH - [可选] 算子原型库的安装路径（原型 so 文件所在目录）
#                        示例: ${CMAKE_BINARY_DIR}/ops/op_proto/custom
#                        用途: 设置为 ASCEND_OPP_PATH 环境变量，供 gen_esb 工具读取算子原型定义
#                        
#                        行为说明:
#                        - 如果提供此参数: 使用指定的原型库路径（优先）
#                        - 如果不提供此参数: 
#                          * 必须提供 ASCEND_INSTALL_PATH 参数
#                          * 自动使用 run 包原型库路径: <ASCEND_INSTALL_PATH>/latest/ops/
#                          * 适合社区环境，开箱即用
#                        
#                        ⚠️ 重要说明:
#                        - 此路径必须指向原型 so 文件所在目录
#                        - 如果使用自定义 OPP_PROTO_TARGET，需确保路径与 target 输出路径一致
#                        - generate_es_package 函数**不负责**安装 so 文件，只**使用**已存在的 so 文件
#                        
#                        路径规范:
#                        - run 包原型库: `<ASCEND_INSTALL_PATH>/latest/ops/`
#                        - 自定义算子: `<base_path>/op_proto/custom`
#                        - 内置算子: `<base_path>/op_proto/built-in`
#                        - 保持这种结构以便与 CANN run 包的原型库加载机制兼容
#
#   OUTPUT_PATH        - [必需] 产物输出的根目录
#                        示例: ${CMAKE_BINARY_DIR}/output/es_packages/math
#                        函数会在此目录下创建以下子目录结构:
#                        OUTPUT_PATH/
#                        ├── include/
#                        │   └── es_<PACKAGE_NAME>/    # 存放生成的 .h 头文件
#                        ├── lib64/                    # 存放编译的 .so 动态库
#                        └── whl/                      # 存放打包的 .whl Python包
#
#   ASCEND_INSTALL_PATH - [可选] CANN run 包安装路径（社区环境使用）
#                        示例: /usr/local/Ascend 或 /usr/local/Ascend/latest
#                        用途: 指定使用外部 run 包中的 gen_esb 工具
#                        说明: 
#                        - 如果不提供，函数会尝试使用源码编译的 gen_esb target（黄区环境）
#                        - 函数会智能处理路径，避免重复 `/latest`：
#                          * 输入 `/usr/local/Ascend` → 使用 `/usr/local/Ascend/latest`
#                          * 输入 `/usr/local/Ascend/latest` → 使用 `/usr/local/Ascend/latest`
#
# 使用示例:
#   # 黄区环境示例（使用源码编译的 gen_esb）
#   generate_es_package(
#       PACKAGE_NAME        math
#       OPP_PROTO_TARGET    opgraph_math
#       OPP_PROTO_LIB_PATH  ${CMAKE_BINARY_DIR}/ops/op_proto/custom
#       OUTPUT_PATH         ${CMAKE_BINARY_DIR}/output/es_packages/math
#   )
#
#   # 社区环境示例1（使用 run 包，最简单）
#   generate_es_package(
#       PACKAGE_NAME        nn
#       OUTPUT_PATH         ${CMAKE_BINARY_DIR}/output/es_packages/nn
#       ASCEND_INSTALL_PATH /usr/local/Ascend
#       # 注意：不需要提供 OPP_PROTO_LIB_PATH，会自动使用 run 包的原型库
#   )
#
#   # 社区环境示例2（使用 run 包 + 自定义原型库路径）
#   generate_es_package(
#       PACKAGE_NAME        nn
#       OPP_PROTO_TARGET    opgraph_nn
#       OPP_PROTO_LIB_PATH  ${CMAKE_BINARY_DIR}/ops/op_proto/built-in
#       OUTPUT_PATH         ${CMAKE_BINARY_DIR}/output/es_packages/nn
#       ASCEND_INSTALL_PATH /usr/local/Ascend
#   )
#
# 生成的目标 (Targets):
#   外部使用的 target（推荐）:
#   - build_es_package_<PACKAGE_NAME>              : 智能构建目标，自动处理重新配置和二次构建
#   - es_package_<PACKAGE_NAME>                    : INTERFACE 库，供链接时使用
#
#   内部 target（自动触发，无需手动使用）:
#   - generate_es_code_<PACKAGE_NAME>              : 代码生成目标
#   - eager_style_generated_<PACKAGE_NAME>         : 共享库目标 (.so)
#   - generate_es_whl_<PACKAGE_NAME>               : wheel 包生成目标
#   - install_es_package_<PACKAGE_NAME>            : 产物安装目标
#
# 使用方如何构建和依赖:
#   步骤1: 首次构建（只需一次 make）
#     make build_es_package_<PACKAGE_NAME>
#     # 此 target 会自动处理：生成代码 → 重新配置 → 编译所有文件 → 安装
#     # 外部无需感知内部的二次构建过程！
#
#   步骤2: 在 CMake 中链接（自动触发构建）
#     add_executable(my_app main.cpp)
#     target_link_libraries(my_app PRIVATE es_package_<PACKAGE_NAME>)
#     # INTERFACE 库依赖智能构建 target，会自动触发构建
#
#   高级用法: 使用父作用域变量（动态获取 target 名称）
#     generate_es_package(PACKAGE_NAME math ...)
#     target_link_libraries(my_app PRIVATE ${ES_PACKAGE_math_INTERFACE_TARGET})
#
# 依赖要求:
#   - CMake 版本: >= 3.17 (使用 CONFIGURE_DEPENDS、configure_file COPYONLY、JOB_POOL 等特性)
#   - gen_esb: 支持两种环境
#     1. 社区环境: 使用 run 包中的 gen_esb，通过 ASCEND_INSTALL_PATH 函数参数指定
#     2. 黄区环境: 使用源码编译的 gen_esb target
#   - eager_style_graph_builder_base: 支持两种来源
#     1. 源码编译的 target（优先）: 如果存在 target，直接使用
#     2. run 包中的库: 在 ASCEND_LIB_DIR 中查找并链接
#   - Python3 可执行文件可用
#   - setuptools 和 wheel Python 包已安装
#
# 注意事项:
#   - 使用 JOB_POOL console 串行化 gen_esb 执行，避免并行构建时的竞态条件（Permission denied/Text file busy）
#   - 自动为 OPP_PROTO_TARGET 添加 JOB_POOL 保护（编译和链接串行化），防止 "file too short" 链接错误
#   - 用户无需手动为原型库 target 设置 JOB_POOL 属性，函数内部自动处理
#
# gen_esb 使用方式:
#   社区环境（基于 run 包开发）:
#     在函数调用时传递 ASCEND_INSTALL_PATH 参数
#     示例: generate_es_package(... ASCEND_INSTALL_PATH /usr/local/Ascend)
#     系统架构会自动检测（x86_64 或 aarch64）
#     
#   黄区环境（无 run 包）:
#     不传递 ASCEND_INSTALL_PATH 参数，确保 gen_esb target 已定义
#     示例: generate_es_package(... )
#     
#   优先级: 如果提供了 ASCEND_INSTALL_PATH 参数，优先使用 run 包中的 gen_esb
#
# 注意事项:
#   1. PACKAGE_NAME 应使用小写字母和下划线，避免特殊字符
#   2. OPP_PATH 必须指向有效的算子库目录，否则代码生成将失败
#   3. 生成的 whl 包版本号默认为 1.0.0，可通过修改函数内 setup.py 模板调整
#   4. 函数会自动处理增量编译，只有当 gen_esb 或依赖变化时才重新生成
#   5. 生成的代码和产物都在 CMAKE_CURRENT_BINARY_DIR 下的临时目录中构建
# ======================================================================================================================

function(generate_es_package)
    # 0. 确保 Python3 可用（用于生成 wheel 包）
    if(NOT Python3_EXECUTABLE)
        find_package(Python3 COMPONENTS Interpreter)
        if(NOT Python3_EXECUTABLE)
            message(WARNING "Python3 not found, wheel package generation will be skipped")
            set(SKIP_WHL_GENERATION TRUE)
        endif()
    endif()
    
    # 1. 解析函数参数
    set(options "")
    set(oneValueArgs PACKAGE_NAME OPP_PROTO_TARGET OPP_PROTO_LIB_PATH OUTPUT_PATH ASCEND_INSTALL_PATH)
    set(multiValueArgs "")
    cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    # 2. 参数校验
    if(NOT ARG_PACKAGE_NAME)
        message(FATAL_ERROR "generate_es_package: PACKAGE_NAME is required")
    endif()
    if(NOT ARG_OUTPUT_PATH)
        message(FATAL_ERROR "generate_es_package: OUTPUT_PATH is required")
    endif()
    
    # 2.1. 规范化 ASCEND_INSTALL_PATH（避免重复 /latest）
    if(ARG_ASCEND_INSTALL_PATH)
        # 检查是否以 /latest 或 /latest/ 结尾
        string(REGEX MATCH "/latest/?$" HAS_LATEST_SUFFIX "${ARG_ASCEND_INSTALL_PATH}")
        
        if(HAS_LATEST_SUFFIX)
            # 已经包含 /latest，去掉尾部的斜杠
            string(REGEX REPLACE "/+$" "" ASCEND_BASE_PATH "${ARG_ASCEND_INSTALL_PATH}")
            message(STATUS "ASCEND_INSTALL_PATH already contains '/latest': ${ARG_ASCEND_INSTALL_PATH}")
            message(STATUS "  Normalized to: ${ASCEND_BASE_PATH}")
        else()
            # 不包含 /latest，需要添加
            set(ASCEND_BASE_PATH "${ARG_ASCEND_INSTALL_PATH}/latest")
            message(STATUS "ASCEND_INSTALL_PATH: ${ARG_ASCEND_INSTALL_PATH}")
            message(STATUS "  Will use: ${ASCEND_BASE_PATH}")
        endif()
    endif()
    
    # 2.2. 处理 OPP_PROTO_LIB_PATH（可选参数）
    if(NOT ARG_OPP_PROTO_LIB_PATH)
        # 如果未提供 OPP_PROTO_LIB_PATH，则必须提供 ASCEND_INSTALL_PATH
        if(NOT ARG_ASCEND_INSTALL_PATH)
            message(FATAL_ERROR "generate_es_package: OPP_PROTO_LIB_PATH 或 ASCEND_INSTALL_PATH 至少需要提供一个\n"
                "  - 如果提供 OPP_PROTO_LIB_PATH: 使用指定的原型库路径\n"
                "  - 如果提供 ASCEND_INSTALL_PATH: 自动使用 run 包原型库路径")
        endif()
        # 自动拼接 run 包的原型库路径（使用规范化后的路径）
        set(ARG_OPP_PROTO_LIB_PATH "${ASCEND_BASE_PATH}/ops")
        message(STATUS "OPP_PROTO_LIB_PATH not provided, using run package path: ${ARG_OPP_PROTO_LIB_PATH}")
    else()
        message(STATUS "Using provided OPP_PROTO_LIB_PATH: ${ARG_OPP_PROTO_LIB_PATH}")
    endif()

    # 2.5. 检查 OPP_PROTO_TARGET 是否存在（可选依赖）
    set(HAS_OPP_PROTO_TARGET FALSE)
    if(ARG_OPP_PROTO_TARGET AND TARGET ${ARG_OPP_PROTO_TARGET})
        set(HAS_OPP_PROTO_TARGET TRUE)
        message(STATUS "generate_es_package: Will add dependency on OPP_PROTO_TARGET '${ARG_OPP_PROTO_TARGET}'")
        
        # 为原型库 target 添加 JOB_POOL 保护，避免并行编译时的竞态条件
        # 这样可以防止 "file too short" 等链接错误
        set_target_properties(${ARG_OPP_PROTO_TARGET} PROPERTIES
            JOB_POOL_COMPILE console
            JOB_POOL_LINK console
        )
        message(STATUS "generate_es_package: Applied JOB_POOL protection to '${ARG_OPP_PROTO_TARGET}'")
    else()
        if(ARG_OPP_PROTO_TARGET)
            message(STATUS "generate_es_package: OPP_PROTO_TARGET '${ARG_OPP_PROTO_TARGET}' not found, skipping dependency")
        else()
            message(STATUS "generate_es_package: OPP_PROTO_TARGET not provided, skipping dependency")
        endif()
    endif()

    # 2.6. 检测 gen_esb 的使用方式
    # 优先级: ASCEND_INSTALL_PATH 参数 > gen_esb target
    if(ARG_ASCEND_INSTALL_PATH)
        # 社区环境: 使用外部 run 包中的 gen_esb
        
        # 自动检测系统架构
        execute_process(
            COMMAND uname -m
            OUTPUT_VARIABLE UNAME_MACHINE
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        
        # 根据 uname -m 结果映射到 ASCEND_ARCH
        if(UNAME_MACHINE MATCHES "x86_64")
            set(ASCEND_ARCH "x86_64-linux")
        elseif(UNAME_MACHINE MATCHES "aarch64")
            set(ASCEND_ARCH "aarch64-linux")
        else()
            message(FATAL_ERROR "generate_es_package: Unsupported architecture: ${UNAME_MACHINE}\n"
                "Supported architectures: x86_64, aarch64")
        endif()
        
        # 使用规范化后的 ASCEND_BASE_PATH（已处理 /latest 后缀）
        set(GEN_ESB_EXE "${ASCEND_BASE_PATH}/${ASCEND_ARCH}/bin/gen_esb")
        set(ASCEND_LIB_DIR "${ASCEND_BASE_PATH}/${ASCEND_ARCH}/lib64")
        
        if(NOT EXISTS ${GEN_ESB_EXE})
            message(FATAL_ERROR "generate_es_package: gen_esb not found at ${GEN_ESB_EXE}\n"
                "Please check ASCEND_INSTALL_PATH: ${ARG_ASCEND_INSTALL_PATH}\n"
                "Normalized base path: ${ASCEND_BASE_PATH}\n"
                "Detected architecture: ${ASCEND_ARCH}")
        endif()
        
        set(USE_EXTERNAL_GEN_ESB TRUE)
        message(STATUS "社区环境: 使用 run 包中的 gen_esb")
        message(STATUS "  - ASCEND_INSTALL_PATH (input): ${ARG_ASCEND_INSTALL_PATH}")
        message(STATUS "  - Base path (normalized): ${ASCEND_BASE_PATH}")
        message(STATUS "  - 自动检测架构: ${ASCEND_ARCH} (uname -m: ${UNAME_MACHINE})")
        message(STATUS "  - gen_esb 路径: ${GEN_ESB_EXE}")
        message(STATUS "  - 库路径: ${ASCEND_LIB_DIR}")
    elseif(TARGET gen_esb)
        # 黄区环境: 使用源码编译的 gen_esb target
        set(USE_EXTERNAL_GEN_ESB FALSE)
        message(STATUS "黄区环境: 使用源码编译的 gen_esb target")
    else()
        message(FATAL_ERROR "generate_es_package: gen_esb 不可用\n"
            "请选择以下方式之一：\n"
            "  1. 黄区环境: 确保 gen_esb target 已定义并构建\n"
            "  2. 社区环境: 在函数调用时传递 ASCEND_INSTALL_PATH 参数\n"
            "     示例: generate_es_package(\n"
            "              PACKAGE_NAME ${PKG_NAME}\n"
            "              ...\n"
            "              ASCEND_INSTALL_PATH /usr/local/Ascend\n"
            "           )")
    endif()

    # 2.7. 使用用户指定的原型库路径
    set(OPP_PROTO_PATH ${ARG_OPP_PROTO_LIB_PATH})
    message(STATUS "Using OPP_PROTO_LIB_PATH: ${OPP_PROTO_PATH}")
    message(STATUS "  Ensure this path matches the actual location of proto library (.so) for target '${ARG_OPP_PROTO_TARGET}'")

    # 2.8. 检测 eager_style_graph_builder_base 的来源
    set(HAS_ES_BASE_TARGET FALSE)
    set(ES_BASE_LIB "")
    
    if(TARGET eager_style_graph_builder_base)
        # 源码编译的 target
        set(HAS_ES_BASE_TARGET TRUE)
        set(ES_BASE_LIB eager_style_graph_builder_base)
        message(STATUS "使用源码编译的 eager_style_graph_builder_base target")
    elseif(USE_EXTERNAL_GEN_ESB AND ASCEND_LIB_DIR)
        # 使用 run 包环境，尝试从 run 包中查找库
        message(STATUS "尝试从 run 包查找 eager_style_graph_builder_base 库...")
        
        # 在 run 包路径中查找库
        find_library(ES_BASE_LIB_FOUND
            NAMES eager_style_graph_builder_base
            PATHS ${ASCEND_LIB_DIR}
            NO_DEFAULT_PATH
        )
        
        if(ES_BASE_LIB_FOUND)
            set(ES_BASE_LIB ${ES_BASE_LIB_FOUND})
            message(STATUS "  找到 run 包中的库: ${ES_BASE_LIB}")
        else()
            message(WARNING "  未在 run 包中找到 eager_style_graph_builder_base 库\n"
                "  路径: ${ASCEND_LIB_DIR}\n"
                "  将尝试使用库名称进行链接")
            # 如果找不到，使用库名称，依赖运行时 LD_LIBRARY_PATH
            set(ES_BASE_LIB eager_style_graph_builder_base)
        endif()
    else()
        # 黄区环境但 target 不存在
        message(WARNING "eager_style_graph_builder_base target 不存在，将尝试使用库名称进行链接\n"
            "  请确保运行时 LD_LIBRARY_PATH 中包含该库的路径")
        set(ES_BASE_LIB eager_style_graph_builder_base)
    endif()

    # 3. 定义目标名称和路径变量
    set(PKG_NAME ${ARG_PACKAGE_NAME})
    set(SO_NAME "eager_style_generated_${PKG_NAME}")
    set(LIB_NAME "libeager_style_generated_${PKG_NAME}.so")
    set(PYTHON_PKG_NAME "es_generated_${PKG_NAME}")
    
    # 临时构建目录
    set(BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/es_package_${PKG_NAME}")
    set(GEN_CODE_DIR "${BUILD_DIR}/generated_code")
    set(PYTHON_BUILD_DIR "${BUILD_DIR}/python_package")
    
    # 输出目录
    set(INCLUDE_DIR "${ARG_OUTPUT_PATH}/include/es_${PKG_NAME}")
    set(LIB_DIR "${ARG_OUTPUT_PATH}/lib64")
    set(WHL_DIR "${ARG_OUTPUT_PATH}/whl")

    message(STATUS "Configuring ES package: ${PKG_NAME}")
    if(HAS_OPP_PROTO_TARGET)
        message(STATUS "  - OPP proto target: ${ARG_OPP_PROTO_TARGET}")
    else()
        message(STATUS "  - OPP proto target: (not provided or not found)")
    endif()
    message(STATUS "  - OPP proto path: ${OPP_PROTO_PATH}")
    message(STATUS "  - Output path: ${ARG_OUTPUT_PATH}")

    # 4. 创建必要的目录
    file(MAKE_DIRECTORY ${BUILD_DIR})
    file(MAKE_DIRECTORY ${GEN_CODE_DIR})
    file(MAKE_DIRECTORY ${PYTHON_BUILD_DIR})
    file(MAKE_DIRECTORY ${INCLUDE_DIR})
    file(MAKE_DIRECTORY ${LIB_DIR})
    file(MAKE_DIRECTORY ${WHL_DIR})

    # 5. 创建占位源文件（仅用于初始配置，避免空源文件列表）
    # 注意：这个文件会在代码生成时被删除
    if(NOT EXISTS ${GEN_CODE_DIR}/placeholder.cpp)
        file(WRITE ${GEN_CODE_DIR}/placeholder.cpp
            "// Placeholder file - will be replaced during build\n"
            "void placeholder_function_${PKG_NAME}() {}\n"
        )
    endif()
    
    # 6. 使用 CONFIGURE_DEPENDS 的 GLOB 动态发现源文件
    # CONFIGURE_DEPENDS 确保当文件变化时 CMake 会自动重新配置
    file(GLOB GENERATED_SOURCES CONFIGURE_DEPENDS
        "${GEN_CODE_DIR}/*.cpp"
    )
    
    # 如果没有找到任何文件（首次配置），只包含 placeholder
    if(NOT GENERATED_SOURCES)
        set(GENERATED_SOURCES "${GEN_CODE_DIR}/placeholder.cpp")
        message(STATUS "No generated sources yet, using placeholder for package '${PKG_NAME}'")
    else()
        list(LENGTH GENERATED_SOURCES NUM_SOURCES)
        message(STATUS "Found ${NUM_SOURCES} source file(s) for package '${PKG_NAME}'")
    endif()
    
    # 7. 定义生成的核心文件（用于依赖跟踪）
    set(GENERATED_AGGREGATE_CPP "${GEN_CODE_DIR}/es_${PKG_NAME}_ops.cpp")
    set(GENERATED_AGGREGATE_H "${GEN_CODE_DIR}/es_${PKG_NAME}_ops.h")
    set(GENERATED_AGGREGATE_C_H "${GEN_CODE_DIR}/es_${PKG_NAME}_ops_c.h")

    # 8. 定义代码生成命令
    set(CODE_GEN_FLAG "${GEN_CODE_DIR}/generated_code.flag")
    
    if(USE_EXTERNAL_GEN_ESB)
        # 使用外部 run 包的 gen_esb
        if(HAS_OPP_PROTO_TARGET)
            add_custom_command(
                OUTPUT ${CODE_GEN_FLAG}
                COMMAND ${CMAKE_COMMAND} -E echo "Generating ES code for package: ${PKG_NAME}"
                # 清理旧文件（包括 placeholder.cpp，确保使用新生成的文件）
                COMMAND ${CMAKE_COMMAND} -E remove -f ${GEN_CODE_DIR}/*.cpp ${GEN_CODE_DIR}/*.h ${GEN_CODE_DIR}/*.py
                COMMAND ${CMAKE_COMMAND} -E env 
                    "LD_LIBRARY_PATH=${ASCEND_LIB_DIR}:$ENV{LD_LIBRARY_PATH}"
                    "ASCEND_OPP_PATH=${OPP_PROTO_PATH}"
                    ${GEN_ESB_EXE}
                    --output_dir=${GEN_CODE_DIR}
                    --module_name=${PKG_NAME}
                # 触摸聚合文件以确保 CONFIGURE_DEPENDS 检测到变化
                COMMAND ${CMAKE_COMMAND} -E touch ${GENERATED_AGGREGATE_CPP}
                COMMAND ${CMAKE_COMMAND} -E touch ${CODE_GEN_FLAG}
                DEPENDS ${ARG_OPP_PROTO_TARGET}
                COMMENT "Generating ES API code for package '${PKG_NAME}' using external gen_esb and source-built opp proto target..."
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT ${CODE_GEN_FLAG}
                COMMAND ${CMAKE_COMMAND} -E echo "Generating ES code for package: ${PKG_NAME}"
                COMMAND ${CMAKE_COMMAND} -E remove -f ${GEN_CODE_DIR}/*.cpp ${GEN_CODE_DIR}/*.h ${GEN_CODE_DIR}/*.py
                COMMAND ${CMAKE_COMMAND} -E env 
                    "LD_LIBRARY_PATH=${ASCEND_LIB_DIR}:$ENV{LD_LIBRARY_PATH}"
                    "ASCEND_OPP_PATH=${OPP_PROTO_PATH}"
                    ${GEN_ESB_EXE}
                    --output_dir=${GEN_CODE_DIR}
                    --module_name=${PKG_NAME}
                # 触摸聚合文件以确保 CONFIGURE_DEPENDS 检测到变化
                COMMAND ${CMAKE_COMMAND} -E touch ${GENERATED_AGGREGATE_CPP}
                COMMAND ${CMAKE_COMMAND} -E touch ${CODE_GEN_FLAG}
                COMMENT "Generating ES API code for package '${PKG_NAME}' using external gen_esb and opp proto..."
                VERBATIM
            )
        endif()
    else()
        # 使用源码编译的 gen_esb target
        if(HAS_OPP_PROTO_TARGET)
            add_custom_command(
                OUTPUT ${CODE_GEN_FLAG}
                COMMAND ${CMAKE_COMMAND} -E echo "Generating ES code for package: ${PKG_NAME}"
                COMMAND ${CMAKE_COMMAND} -E remove -f ${GEN_CODE_DIR}/*.cpp ${GEN_CODE_DIR}/*.h ${GEN_CODE_DIR}/*.py
                COMMAND ${CMAKE_COMMAND} -E env ASCEND_OPP_PATH=${OPP_PROTO_PATH} 
                    $<TARGET_FILE:gen_esb> 
                    --output_dir=${GEN_CODE_DIR}
                    --module_name=${PKG_NAME}
                # 触摸聚合文件以确保 CONFIGURE_DEPENDS 检测到变化
                COMMAND ${CMAKE_COMMAND} -E touch ${GENERATED_AGGREGATE_CPP}
                COMMAND ${CMAKE_COMMAND} -E touch ${CODE_GEN_FLAG}
                DEPENDS gen_esb ${ARG_OPP_PROTO_TARGET}
                COMMENT "Generating ES API code for package '${PKG_NAME}' using source-built gen_esb and opp proto target..."
                JOB_POOL console
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT ${CODE_GEN_FLAG}
                COMMAND ${CMAKE_COMMAND} -E echo "Generating ES code for package: ${PKG_NAME}"
                COMMAND ${CMAKE_COMMAND} -E remove -f ${GEN_CODE_DIR}/*.cpp ${GEN_CODE_DIR}/*.h ${GEN_CODE_DIR}/*.py
                COMMAND ${CMAKE_COMMAND} -E env ASCEND_OPP_PATH=${OPP_PROTO_PATH} 
                    $<TARGET_FILE:gen_esb> 
                    --output_dir=${GEN_CODE_DIR}
                    --module_name=${PKG_NAME}
                # 触摸聚合文件以确保 CONFIGURE_DEPENDS 检测到变化
                COMMAND ${CMAKE_COMMAND} -E touch ${GENERATED_AGGREGATE_CPP}
                COMMAND ${CMAKE_COMMAND} -E touch ${CODE_GEN_FLAG}
                DEPENDS gen_esb
                COMMENT "Generating ES API code for package '${PKG_NAME}' using source-built gen_esb and external opp proto..."
                JOB_POOL console
                VERBATIM
            )
        endif()
    endif()

    # 9. 创建自定义目标触发代码生成
    set(CODE_GEN_TARGET "generate_es_code_${PKG_NAME}")
    add_custom_target(${CODE_GEN_TARGET} ALL
        DEPENDS ${CODE_GEN_FLAG}
    )

    # 10. 创建共享库目标
    # 使用 GLOB CONFIGURE_DEPENDS 发现的源文件列表
    add_library(${SO_NAME} SHARED ${GENERATED_SOURCES})

    # 11. 标记生成的文件属性（告诉 CMake 这些文件将在构建时生成）
    # 关键：GENERATED 属性让 CMake 知道这些文件目前不存在，但会在构建时生成
    # 这样即使第一次配置时文件不存在，也不会报错
    set_source_files_properties(
        ${GENERATED_SOURCES}
        PROPERTIES GENERATED TRUE
    )

    # 12. 确保代码生成完成后再编译
    # 这个依赖关系确保：先执行 CODE_GEN_TARGET 生成文件，再编译 SO_NAME
    add_dependencies(${SO_NAME} ${CODE_GEN_TARGET})

    # 13. 配置共享库编译选项
    # target_compile_options(${SO_NAME} PRIVATE ${AIR_COMMON_DYNAMIC_COMPILE_OPTION})
    
    target_include_directories(${SO_NAME} PUBLIC
        ${GEN_CODE_DIR}
    )
    
    # 如果使用社区环境，添加 run 包的头文件路径
    if(USE_EXTERNAL_GEN_ESB AND ASCEND_BASE_PATH)
        target_include_directories(${SO_NAME} PUBLIC
            ${ASCEND_BASE_PATH}/include
            ${ASCEND_BASE_PATH}/include/ge/
            ${ASCEND_BASE_PATH}/include/external/
        )
    endif()

    # 如果使用 run 包的库，添加库搜索路径
    if(USE_EXTERNAL_GEN_ESB AND ASCEND_LIB_DIR AND NOT HAS_ES_BASE_TARGET)
        target_link_directories(${SO_NAME} PUBLIC ${ASCEND_LIB_DIR})
    endif()

    target_link_libraries(${SO_NAME}
        PUBLIC
        ${ES_BASE_LIB}
    )

    # 14. 设置共享库输出名称
    set_target_properties(${SO_NAME} PROPERTIES
        OUTPUT_NAME "eager_style_generated_${PKG_NAME}"
        PREFIX "lib"
        SUFFIX ".so"
    )

    # 15. 创建生成 setup.py 的辅助脚本
    set(PYTHON_PKG_DIR "${PYTHON_BUILD_DIR}/${PYTHON_PKG_NAME}")
    set(SETUP_PY_FILE "${PYTHON_BUILD_DIR}/setup.py")
    set(CREATE_SETUP_SCRIPT "${BUILD_DIR}/create_setup.cmake")
    
    # 写入辅助脚本用于在构建时生成 setup.py
    file(WRITE ${CREATE_SETUP_SCRIPT} "# Auto-generated script for creating setup.py
file(WRITE \"${SETUP_PY_FILE}\" \"from setuptools import setup, find_packages

setup(
    name='${PYTHON_PKG_NAME}',
    version='1.0.0',
    description='ES Generated API for ${PKG_NAME} operators',
    author='Huawei Technologies Co., Ltd.',
    packages=find_packages(),
    python_requires='>=3.7',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
)
\")
message(STATUS \"Created setup.py for package '${PKG_NAME}'\")
")

    # 18. 创建 Python 包结构的命令
    set(WHL_GEN_FLAG "${PYTHON_BUILD_DIR}/whl_generated.flag")
    
    # 创建 __init__.py 内容生成脚本
    set(CREATE_INIT_SCRIPT "${BUILD_DIR}/create_init.cmake")
    file(WRITE ${CREATE_INIT_SCRIPT} "# Auto-generated script for creating __init__.py
file(WRITE \"${PYTHON_PKG_DIR}/__init__.py\" \"# Auto-generated ES API for ${PKG_NAME}
from .es_${PKG_NAME}_ops import *
\")
")
    
    # 创建拷贝 Python 文件的脚本
    set(COPY_PY_SCRIPT "${BUILD_DIR}/copy_py_files.cmake")
    file(WRITE ${COPY_PY_SCRIPT} "# Auto-generated script for copying Python files
file(GLOB PY_FILES \"${GEN_CODE_DIR}/*.py\")
foreach(py_file \${PY_FILES})
    get_filename_component(filename \${py_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.17)
    configure_file(\${py_file} \"${PYTHON_PKG_DIR}/\${filename}\" COPYONLY)
    message(STATUS \"Copied: \${filename}\")
endforeach()
")
    
    # 检查是否跳过 wheel 包生成
    if(NOT SKIP_WHL_GENERATION)
        add_custom_command(
            OUTPUT ${WHL_GEN_FLAG}
            COMMAND ${CMAKE_COMMAND} -E echo "Building Python wheel for package: ${PYTHON_PKG_NAME}"
            # 清理旧的构建产物
            COMMAND ${CMAKE_COMMAND} -E remove_directory ${PYTHON_BUILD_DIR}/${PYTHON_PKG_NAME}
            COMMAND ${CMAKE_COMMAND} -E remove_directory ${PYTHON_BUILD_DIR}/build
            COMMAND ${CMAKE_COMMAND} -E remove_directory ${PYTHON_BUILD_DIR}/dist
            COMMAND ${CMAKE_COMMAND} -E remove_directory ${PYTHON_BUILD_DIR}/*.egg-info
            # 创建 Python 包目录结构
            COMMAND ${CMAKE_COMMAND} -E make_directory ${PYTHON_PKG_DIR}
            # 拷贝生成的 Python 文件
            COMMAND ${CMAKE_COMMAND} -P ${COPY_PY_SCRIPT}
            # 创建 __init__.py
            COMMAND ${CMAKE_COMMAND} -P ${CREATE_INIT_SCRIPT}
            # 创建 setup.py
            COMMAND ${CMAKE_COMMAND} -P ${CREATE_SETUP_SCRIPT}
            # 构建 wheel 包 - 修复 chdir 语法
            COMMAND cd ${PYTHON_BUILD_DIR} && ${Python3_EXECUTABLE} setup.py bdist_wheel --dist-dir=${PYTHON_BUILD_DIR}/dist
            # 标记完成
            COMMAND ${CMAKE_COMMAND} -E touch ${WHL_GEN_FLAG}
            DEPENDS ${CODE_GEN_FLAG} ${CODE_GEN_TARGET}
            COMMENT "Building Python wheel package for '${PYTHON_PKG_NAME}'..."
            WORKING_DIRECTORY ${PYTHON_BUILD_DIR}
        )
    else()
        # 如果跳过 wheel 生成，创建一个空的 flag 文件
        add_custom_command(
            OUTPUT ${WHL_GEN_FLAG}
            COMMAND ${CMAKE_COMMAND} -E echo "Skipping wheel generation (Python3 not found)"
            COMMAND ${CMAKE_COMMAND} -E touch ${WHL_GEN_FLAG}
            DEPENDS ${CODE_GEN_FLAG} ${CODE_GEN_TARGET}
            COMMENT "Skipping Python wheel package generation for '${PYTHON_PKG_NAME}'"
        )
    endif()

    # 19. 创建 wheel 生成目标
    set(WHL_GEN_TARGET "generate_es_whl_${PKG_NAME}")
    add_custom_target(${WHL_GEN_TARGET} ALL
        DEPENDS ${WHL_GEN_FLAG}
    )

    # 20. 创建拷贝头文件的脚本
    set(COPY_HEADERS_SCRIPT "${BUILD_DIR}/copy_headers.cmake")
    file(WRITE ${COPY_HEADERS_SCRIPT} "# Auto-generated script for copying headers
file(GLOB H_FILES \"${GEN_CODE_DIR}/*.h\")
foreach(h_file \${H_FILES})
    get_filename_component(filename \${h_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.17)
    configure_file(\${h_file} \"${INCLUDE_DIR}/\${filename}\" COPYONLY)
    message(STATUS \"Copied header: \${filename}\")
endforeach()
")
    
    # 创建拷贝 whl 文件的脚本
    set(COPY_WHL_SCRIPT "${BUILD_DIR}/copy_whl.cmake")
    file(WRITE ${COPY_WHL_SCRIPT} "# Auto-generated script for copying whl files
file(GLOB WHL_FILES \"${PYTHON_BUILD_DIR}/dist/*.whl\")
foreach(whl_file \${WHL_FILES})
    get_filename_component(filename \${whl_file} NAME)
    # 使用 configure_file 替代 COPY_FILE (兼容 CMake 3.17)
    configure_file(\${whl_file} \"${WHL_DIR}/\${filename}\" COPYONLY)
    message(STATUS \"Copied wheel: \${filename}\")
endforeach()
")
    
    # 21. 安装头文件到 include 目录
    set(INSTALL_FLAG "${BUILD_DIR}/install.flag")
    add_custom_command(
        OUTPUT ${INSTALL_FLAG}
        COMMAND ${CMAKE_COMMAND} -E echo "Installing ES package: ${PKG_NAME}"
        # 拷贝头文件
        COMMAND ${CMAKE_COMMAND} -P ${COPY_HEADERS_SCRIPT}
        # 拷贝共享库
        COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_FILE:${SO_NAME}> ${LIB_DIR}/
        # 拷贝 wheel 包
        COMMAND ${CMAKE_COMMAND} -P ${COPY_WHL_SCRIPT}
        # 标记完成
        COMMAND ${CMAKE_COMMAND} -E touch ${INSTALL_FLAG}
        DEPENDS ${SO_NAME} ${WHL_GEN_FLAG} ${WHL_GEN_TARGET}
        # DEPENDS ${SO_NAME}
        COMMENT "Installing ES package '${PKG_NAME}' to ${ARG_OUTPUT_PATH}"
        VERBATIM
    )

    # 22. 创建安装目标（内部使用）
    set(INSTALL_TARGET "install_es_package_${PKG_NAME}")
    add_custom_target(${INSTALL_TARGET}
        DEPENDS ${INSTALL_FLAG}
    )

    # 22.5. 创建智能构建包装脚本（自动处理重新配置和二次构建）
    set(SMART_BUILD_SCRIPT "${BUILD_DIR}/smart_build.cmake")
    file(WRITE ${SMART_BUILD_SCRIPT} "# Auto-generated smart build script
# This script ensures all generated sources are compiled correctly

set(BUILD_DIR \"${CMAKE_BINARY_DIR}\")
set(INSTALL_TARGET \"${INSTALL_TARGET}\")
set(SO_TARGET \"${SO_NAME}\")
set(GEN_CODE_DIR \"${GEN_CODE_DIR}\")

# Step 1: 首次构建，生成代码和编译（可能只有 placeholder）
message(STATUS \"[Smart Build] Step 1: Building internal targets...\")
execute_process(
    COMMAND \${CMAKE_COMMAND} --build . --target \${INSTALL_TARGET} -j1
    WORKING_DIRECTORY \${BUILD_DIR}
    RESULT_VARIABLE BUILD_RESULT
)

if(NOT BUILD_RESULT EQUAL 0)
    message(FATAL_ERROR \"[Smart Build] Step 1 failed with code \${BUILD_RESULT}\")
endif()

# Step 2: 检查是否有新生成的源文件
file(GLOB CURRENT_CPP_FILES \"\${GEN_CODE_DIR}/*.cpp\")
list(FILTER CURRENT_CPP_FILES EXCLUDE REGEX \"placeholder\\\\.cpp$\")

list(LENGTH CURRENT_CPP_FILES NUM_FILES)
message(STATUS \"[Smart Build] Found \${NUM_FILES} generated source file(s)\")

# Step 3: 如果有生成的文件，触发重新配置和重新构建
if(NUM_FILES GREATER 0)
    message(STATUS \"[Smart Build] Step 2: Reconfiguring to include generated sources...\")
    execute_process(
        COMMAND \${CMAKE_COMMAND} .
        WORKING_DIRECTORY \${BUILD_DIR}
        RESULT_VARIABLE CONFIG_RESULT
    )
    
    if(NOT CONFIG_RESULT EQUAL 0)
        message(FATAL_ERROR \"[Smart Build] Reconfiguration failed with code \${CONFIG_RESULT}\")
    endif()
    
    message(STATUS \"[Smart Build] Step 3: Rebuilding with all generated sources...\")
    execute_process(
        COMMAND \${CMAKE_COMMAND} --build . --target \${INSTALL_TARGET} -j32
        WORKING_DIRECTORY \${BUILD_DIR}
        RESULT_VARIABLE REBUILD_RESULT
    )
    
    if(NOT REBUILD_RESULT EQUAL 0)
        message(FATAL_ERROR \"[Smart Build] Rebuild failed with code \${REBUILD_RESULT}\")
    endif()
    
    message(STATUS \"[Smart Build] ✓ Successfully built ES package '${PKG_NAME}' with \${NUM_FILES} source file(s)\")
else()
    message(STATUS \"[Smart Build] ✓ Build completed (no generated sources found)\")
endif()
")

    # 22.6. 创建智能构建目标（供外部 make 使用，自动处理二次构建）
    set(SMART_BUILD_TARGET "build_es_package_${PKG_NAME}")
    add_custom_target(${SMART_BUILD_TARGET}
        COMMAND ${CMAKE_COMMAND} -P ${SMART_BUILD_SCRIPT}
        COMMENT "Smart building ES package '${PKG_NAME}' (auto-handling reconfiguration)..."
        USES_TERMINAL
    )

    # 23. 创建 INTERFACE 库作为统一接口（供使用方链接）
    set(INTERFACE_TARGET "es_package_${PKG_NAME}")
    add_library(${INTERFACE_TARGET} INTERFACE)
    
    # INTERFACE 库依赖智能构建目标（确保外部链接时会触发智能构建）
    add_dependencies(${INTERFACE_TARGET} ${SMART_BUILD_TARGET})
    
    # 设置头文件搜索路径（使用安装后的路径）
    target_include_directories(${INTERFACE_TARGET} INTERFACE
        ${ARG_OUTPUT_PATH}/include
        ${INCLUDE_DIR}
    )
    
    # 如果使用 run 包的库，添加库搜索路径（传递给使用方）
    if(USE_EXTERNAL_GEN_ESB AND ASCEND_LIB_DIR AND NOT HAS_ES_BASE_TARGET)
        target_link_directories(${INTERFACE_TARGET} INTERFACE ${ASCEND_LIB_DIR})
    endif()
    
    # 链接到生成的共享库
    target_link_libraries(${INTERFACE_TARGET} INTERFACE
        ${SO_NAME}
    )
    
    # 通过父作用域变量返回 INTERFACE target 名称（可选，供高级用户使用）
    set(ES_PACKAGE_${PKG_NAME}_INTERFACE_TARGET ${INTERFACE_TARGET} PARENT_SCOPE)

    # 24. 输出总结信息
    message(STATUS "ES package '${PKG_NAME}' configured successfully:")
    message(STATUS "  - Smart build target (recommended): ${SMART_BUILD_TARGET}")
    message(STATUS "  - Interface target (for linking): ${INTERFACE_TARGET}")
    message(STATUS "  - Internal targets:")
    message(STATUS "    * Code generation: ${CODE_GEN_TARGET}")
    message(STATUS "    * Shared library: ${SO_NAME}")
    message(STATUS "    * Wheel generation: ${WHL_GEN_TARGET}")
    message(STATUS "    * Install: ${INSTALL_TARGET}")
    message(STATUS "  - Library name: ${LIB_NAME}")
    message(STATUS "  - Python package: ${PYTHON_PKG_NAME}")
    if(HAS_ES_BASE_TARGET)
        message(STATUS "  - ES base library: eager_style_graph_builder_base (target)")
    else()
        message(STATUS "  - ES base library: ${ES_BASE_LIB} (from library)")
    endif()
    message(STATUS "")
    message(STATUS " Quick Start:")
    message(STATUS "  1. Build package:  make ${SMART_BUILD_TARGET}")
    message(STATUS "  2. Use in CMake:   target_link_libraries(your_target PRIVATE ${INTERFACE_TARGET})")
    message(STATUS "")
    message(STATUS " Note: The smart build target auto-handles reconfiguration, no need to make twice!")

endfunction()

