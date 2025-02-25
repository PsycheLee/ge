#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
#-------------------------------------------------------------------
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import os
import subprocess
import shutil
import tempfile
from ascbc_kernel_compile import ascbc_kernel_compile, camel_to_snake
from tbe.common.buildcfg import get_current_build_config
from pyautofuse import Schedule, CodeGen, ascir


def generate_cmake_lists(asc_graph_name, kernel_name, host_build_dir):
    source = f"################ {kernel_name}.so ################\n"

    source += f"add_library({kernel_name} SHARED\n"
    source += f"    {asc_graph_name}_tiling_func.cpp\n"
    source += f"    {asc_graph_name}_infershape.cpp\n"
    source += f"    {asc_graph_name}_get_kernel.cpp\n"
    source += ")\n\n"

    source += f"target_compile_options({kernel_name} PRIVATE\n"
    source += "    -O2 -fno-common -Werror -Wextra -Wfloat-equal -fvisibility=default\n"
    source += ")\n\n"
    source += "message(STATUS \"Using environment variable ASCEND_INSTALL_PATH: $ENV{ASCEND_INSTALL_PATH}\")\n"
    source += f"target_include_directories({kernel_name} PRIVATE\n"
    source += "    $ENV{ASCEND_INSTALL_PATH}/include\n"
    source += "    )\n"

    with open(host_build_dir + "/CMakeLists.txt", "w") as cmake_file:
        cmake_file.write(source)


def generate_file(dst_dir, file_name, text):
    os.makedirs(dst_dir, exist_ok=True)
    file_path = os.path.join(dst_dir, file_name)
    with open(file_path, "w") as file:
        file.write(text)


def ascbc_host_compile(graph_name, kernel_name, host_build_dir):
    generate_cmake_lists(graph_name, kernel_name, host_build_dir)
    # 切换到临时工作目录
    os.chdir(host_build_dir)
    current_directory = os.getcwd()

    cmake_command = ["cmake", "-S", ".", "-B", "./"]

    # 运行CMake
    subprocess.run(cmake_command)

    # 定义 CMake 编译命令
    make_command = ["make", "-C", "./", '-j']
    # 编译生成so
    subprocess.run(make_command)


def asc_codegen_compile(*args, **kwargs):
    """自动融合算子注册到tefusion的统一编译入口，编译完成后，将编译后的`so`和`json`写入`kernel meta`目录
    **args**
    * inputs：包含输入shape、dtype
    * outputs：包含输出shape、dtype
    * attrs：对于自动融合节点，不存在原型属性，因此该字段不存在

    **kwargs**
    * fused_graph: hint graph序列化后的字符串
    * shape_info: shape的符号化信息，存储了如`s0`是第0个输入的第2个维度信息
    * kernel_name: kernel name用于生成so名称
    """

    def asc_codegen_compile_with_tmpdir(*args, temp_dir, **kwargs):
        #反序列化graph和shape_info
        graph = ascir.utils.deserialize(type='asc_graph', obj=kwargs['fused_graph'])
        shape_info = ascir.utils.deserialize(type='shape_info', obj=kwargs['shape_info'])
        
        #获取graph信息
        graph_name = camel_to_snake(graph.get_name())
        input_num = graph.get_input_num()
        output_num = graph.get_output_num()
        kernel_name = args[-1]

        #编译device kernel文件生成.o和.json
        sched = Schedule()
        impl_graphs = sched.schedule(graph)
        code_gen = CodeGen()
        tiling_data_src, op_kernel_src = code_gen.device_code_generator(graph, impl_graphs, shape_info)
        kernel_build_dir = os.path.join(temp_dir, "device")
        os.makedirs(kernel_build_dir, exist_ok=True)
        generate_file(kernel_build_dir, graph_name + "_tiling_data.h", tiling_data_src)
        generate_file(kernel_build_dir, graph_name + "_op_kernel.cpp", op_kernel_src)
        kernel_file, json_file = ascbc_kernel_compile(args, graph_name=graph_name, kernel_name=kernel_name,
            input_num=input_num, output_num=output_num,
            temp_build_dir=kernel_build_dir, kernel_meta_dir=kernel_meta_dir, impl_mode=kwargs['impl_mode'])
        
        #编译host so
        tiling_func_src, infershape_src, get_kernel_src = code_gen.host_code_generator(graph, impl_graphs, shape_info,
            kwargs['output_symbol_shape'], kernel_file, json_file)
        host_build_dir = os.path.join(temp_dir, "host")
        os.makedirs(host_build_dir, exist_ok=True)
        generate_file(host_build_dir, graph_name + "_tiling_data.h", tiling_data_src)
        generate_file(host_build_dir, graph_name + "_tiling_func.cpp", tiling_func_src)
        generate_file(host_build_dir, graph_name + "_infershape.cpp", infershape_src)
        generate_file(host_build_dir, graph_name + "_get_kernel.cpp", get_kernel_src)
        ascbc_host_compile(graph_name, kernel_name, host_build_dir)
        
        #拷贝so和json
        host_so = os.path.join(host_build_dir, f"lib{kernel_name}.so")
        shutil.copy(host_so, kernel_meta_dir)

    
    kernel_meta_dir = os.path.join(get_current_build_config("kernel_meta_parent_dir"), "kernel_meta")
    kernel_name = args[-1]
    with tempfile.TemporaryDirectory(prefix=kernel_name, dir=kernel_meta_dir) as temp_dir:
        asc_codegen_compile_with_tmpdir(*args, temp_dir=temp_dir, **kwargs)