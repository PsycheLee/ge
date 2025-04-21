import os
import sys
import tempfile
import argparse
import subprocess
from typing import List
import ascendc_compile
import re


def camel_to_snake(camel_str):
    snake_str = re.sub(r'(?<!^)(?=[A-Z])', '_', camel_str).lower()
    return snake_str

def get_output_real_path(argv: List[str]):
    args = parse_compile_args(argv)

    dst_dir = os.path.realpath(args.output_file)
    if not os.path.exists(dst_dir):
        os.makedirs(dst_dir)
    return dst_dir

def parse_compile_args(argv: List[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument('-v', '--soc_version', type=str, default='ascend910b1', help='Target soc version.')
    parser.add_argument('--compile_options',  help='Compile options.')
    parser.add_argument('--job', type=str, help='Jobs num.')
    parser.add_argument('--output_file', required=True, type=str, help='Destination directory.')

    return parser.parse_args(argv)

def generate_file(dst_dir, file_name, text):
    os.makedirs(dst_dir, exist_ok=True)
    file_path = os.path.join(dst_dir, file_name)
    with open(file_path, "w") as file:
        file.write(text)

def jit_compile(graph_name, tiling_def, host_tiling, op_kernel, argv: List[str]):
    # 使用上下文管理器确保临时目录在结束时被删除
    with tempfile.TemporaryDirectory() as temp_dir:
        print("创建临时目录路径：", temp_dir)

        temp_build_dir = os.path.join(temp_dir, "build")
        os.makedirs(temp_build_dir, exist_ok=True) #确保build目录存在
        print('创建临时build目录路径:', temp_build_dir)
        graph_name = camel_to_snake(graph_name)

        generate_file(temp_build_dir, graph_name + "_tiling_data.h", tiling_def)
        generate_file(temp_build_dir, graph_name + "_tiling_func.cpp", host_tiling)
        generate_file(temp_build_dir, graph_name + "_op_kernel.cpp", op_kernel)

        argv.extend(["--host_files", temp_build_dir + "/" + graph_name + "_tiling_func.cpp"])
        argv.extend(["--device_files", temp_build_dir + "/" + graph_name + "_op_kernel.cpp"])

        ascendc_compile.main(argv, temp_dir)