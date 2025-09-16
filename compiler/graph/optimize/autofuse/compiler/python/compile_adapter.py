import os
import sys
import tempfile
import argparse
import subprocess
from typing import List
from autofuse import ascendc_compile
from autofuse.ascendc_compile import str2bool
import re

def camel_to_snake(camel_str):
    snake_str = re.sub(r'(?<!^)(?=[A-Z])', '_', camel_str).lower()
    return snake_str

def parse_compile_args(argv: List[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_name', default='autofuse', type=str, help='Graph name.')
    parser.add_argument('--output_file', required=True, type=str, help='Destination directory.')
    parser.add_argument('--output_path', default='', type=str, help='Output directory.')
    parser.add_argument('--force_unknown', default=False, type=str2bool, help='force unknown shape.')
    parser.add_argument('--config_file', default='', type=str, help='PGO tiling config file after turning.')
    return parser.parse_args(argv)

def generate_file(dst_dir, file_name, text):
    os.makedirs(dst_dir, exist_ok=True)
    file_path = os.path.join(dst_dir, file_name)
    with open(file_path, "w") as file:
        file.write(text)


def get_dfx_env_result():
    result = {}
    # 获取环境变量AUTOFUSE_DFX_FLAGS的值
    dfx_flags = os.getenv('AUTOFUSE_DFX_FLAGS')
    if not dfx_flags:
        return result

    params = dfx_flags.split(';')
    for param in params:
        # 检查包含等号
        if '=' in param:
            # 分割键值对 只分割一次 避免值存在等号场景
            key_part, value_part = param.split('=', 1)
            # 去除key前面的--
            key = key_part.lstrip('-')
            result[key] = value_part

    return result

def get_debug_flag():
    dfx_dict = get_dfx_env_result()
    debug_flag = dfx_dict.get('codegen_compile_debug', "false")
    flg = debug_flag.lower()
    if flg == 'true':
        return True
    else:
        return False


def get_pgo_env_flag():
    result = {}
    # 获取环境变量AUTOFUSE_DFX_FLAGS的值
    dfx_flags = os.getenv('AUTOFUSE_FLAGS')
    if not dfx_flags:
        return result

    params = dfx_flags.split(';')
    for param in params:
        # 检查包含等号
        if '=' in param:
            # 分割键值对 只分割一次 避免值存在等号场景
            key_part, value_part = param.split('=', 1)
            # 去除key前面的--
            key = key_part.lstrip('-')
            result[key] = value_part

    debug_flag = result.get('autofuse_enable_pgo', "false")
    flg = debug_flag.lower()
    if flg == 'true':
        return True
    else:
        return False


def compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv: List[str]):
    print("创建临时目录路径：", temp_dir)
    args = parse_compile_args(argv)

    temp_build_dir = os.path.join(temp_dir, "build")
    os.makedirs(temp_build_dir, exist_ok=True)
    print('创建临时build目录路径:', temp_build_dir)
    args.graph_name = camel_to_snake(args.graph_name)

    generate_file(os.path.join(temp_build_dir, "host"), "autofuse_tiling_data.h", tiling_def)
    generate_file(os.path.join(temp_build_dir, "host"), args.graph_name + "_tiling_func.cpp", host_tiling)
    generate_file(os.path.join(temp_build_dir, "device"), "autofuse_tiling_data.h", tiling_def)
    generate_file(os.path.join(temp_build_dir, "device"), args.graph_name + "_op_kernel.cpp", op_kernel)

    argv.extend(["--host_files", os.path.join(temp_build_dir, "host") + "/" + args.graph_name + "_tiling_func.cpp"])
    argv.extend(["--device_files", os.path.join(temp_build_dir, "device") + "/" + args.graph_name + "_op_kernel.cpp"])

    ascendc_compile.main(argv, temp_dir)


def jit_compile(tiling_def, host_tiling, op_kernel, argv: List[str]):
    args = parse_compile_args(argv)
    if args.output_path != '':
        compile_inner(tiling_def, host_tiling, op_kernel, args.output_path, argv)
        return

    # 使用上下文管理器确保临时目录在结束时被删除
    compile_debug = get_debug_flag()
    if not compile_debug:
        with tempfile.TemporaryDirectory() as temp_dir:
            compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv)
    else:
        temp_dir = tempfile.mkdtemp()
        compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv)