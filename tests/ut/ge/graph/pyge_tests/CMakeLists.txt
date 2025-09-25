# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# 设置安装目录
set(PYGE_TEST_INSTALL_DIR ${CMAKE_CURRENT_BINARY_DIR}/ge_py_install)

# 安装 ge-py 包到指定目录
# eager_style_graph_builder_base的so需要单独拷贝，因为ge_py的安装脚本中没有安装eager_style_graph_builder_base的so
# 运行环境下因为此so随着Run包安装，放在LD_LIBRARY_PATH中，所以运行环境无问题
add_custom_command(
        OUTPUT ${PYGE_TEST_INSTALL_DIR}/.installed
        COMMAND ${CMAKE_COMMAND} -E remove -rf ${PYGE_TEST_INSTALL_DIR}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${PYGE_TEST_INSTALL_DIR}
        COMMAND ${HI_PYTHON} -m pip install --target ${PYGE_TEST_INSTALL_DIR} ${CMAKE_BINARY_DIR}/python/ge/ge_py-0.0.1-py3-none-any.whl --force-reinstall
        COMMAND ${CMAKE_COMMAND} -E touch ${PYGE_TEST_INSTALL_DIR}/.installed
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:eager_style_graph_builder_base> ${PYGE_TEST_INSTALL_DIR}/ge/_capi/
        DEPENDS ge_python
        COMMENT "Installing ge-py package for pyge_tests"
)

# 创建安装目标
add_custom_target(install_ge_py_for_tests DEPENDS ${PYGE_TEST_INSTALL_DIR}/.installed)