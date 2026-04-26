#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import os
import re
import sys
import shutil
import tempfile
import argparse
import subprocess
import platform
from typing import List
PYF_PATH = os.path.dirname(os.path.realpath(__file__))
ASCEND_PATH = os.path.join(PYF_PATH, "..", "..", "..")
machine = platform.machine()
if not os.path.exists(ASCEND_PATH):
    ASCEND_PATH = os.getenv("ASCEND_HOME_PATH", ASCEND_PATH)

class ExtractError(Exception):
    """Extract host stub base exception."""

class ArgumentError(ExtractError):
    """Argument error."""

class CompileError(ExtractError):
    """Compile error."""


def get_soc_type(args):
    """根据 soc_version 返回对应的类型"""
    if args.soc_version.startswith("Ascend910B"):
        return "dav-2201"
    elif args.soc_version.startswith("Ascend910_93"):
        return "dav-2201"
    elif args.soc_version.startswith("Ascend950"):
        return "dav-3510"
    else:
        raise ValueError(f"Unsupported soc_version: {args.soc_version}")


def run_compile_command(cmd: List[str], stage_name):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        error_msg = f"{stage_name} compile failed with code {result.returncode}"
        if result.stderr:
            error_msg += f"\nstderr: {result.stderr}"
        raise CompileError(error_msg)
    if result.stdout:
        print(f"[{stage_name}] {result.stdout}")


def compile_host_only(args: argparse.Namespace, temp_dir, use_asc=True):
    base_host_file = os.path.basename(args.host_files)
    soc_version = get_soc_type(args)
    host_compile_cmd = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        "-D", "kernel_EXPORTS",
        "-I", f"{temp_dir}/host",
        "-I", f"{ASCEND_PATH}/include",
        "-I", f"{ASCEND_PATH}/include/base",
        "-I", f"{ASCEND_PATH}/include/experiment",
        "-I", f"{ASCEND_PATH}/{machine}-linux/include",
        "-I", f"{ASCEND_PATH}/{machine}-linux/ascendc/include/highlevel_api/tiling/platform",
        "-fPIC", f"--npu-arch={soc_version}", "-O2", "-fno-common", "-Wextra", "-Wfloat-equal", "-fvisibility=default",
        f"{args.compile_options}",
        "-D", "_GLIBCXX_USE_CXX11_ABI=0",
        "-D", "LOG_CPP", "-o",
        f"{temp_dir}/host/{base_host_file}.o", "-c"]
    if use_asc:
        host_compile_cmd.extend(["-x", "asc"])
    host_compile_cmd.append(f"{temp_dir}/host/{base_host_file}")
    run_compile_command(host_compile_cmd, "Host")
    return f"{temp_dir}/host/{base_host_file}.o"


def compile_device_only(args: argparse.Namespace, temp_dir):
    base_device_file = os.path.basename(args.device_files)
    soc_version = get_soc_type(args)
    device_compile_cmd = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        "-I", f"{temp_dir}/device",
        "-fPIC", "-D", "HAVE_TILING", "-D", "AUTO_FUSE_DEVICE=1", f"--npu-arch={soc_version}",
        "-o", f"{temp_dir}/device/{base_device_file}.o",
        "-c", "-x", "asc", f"{temp_dir}/device/{base_device_file}"]
    run_compile_command(device_compile_cmd, "Device")
    return f"{temp_dir}/device/{base_device_file}.o"


def link_host_device(args: argparse.Namespace, host_obj_path, device_obj_path):
    target_path = os.path.dirname(os.path.dirname(device_obj_path))
    target_file = os.path.join(target_path, os.path.basename(args.output_file))
    link_command = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        host_obj_path,
        device_obj_path,
        "-fPIC", "--shared",
        "-o", f"{target_file}"]
    run_compile_command(link_command, "Link")
    return target_file


def link_host_only(args: argparse.Namespace, host_obj_path):
    host_dir = os.path.dirname(host_obj_path)
    target_file = os.path.join(os.path.dirname(host_dir), os.path.basename(args.output_file))
    link_command = [
        f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng",
        host_obj_path,
        "-fPIC", "--shared", "-lstdc++",
        "-o", f"{target_file}"]
    run_compile_command(link_command, "LinkHost")
    dst_file = os.path.realpath(args.output_file)
    dst_dir_path = os.path.dirname(dst_file)
    if not os.path.exists(dst_dir_path):
        os.makedirs(dst_dir_path)
    shutil.copy(target_file, dst_file)
    print(f'copy file {target_file} to {dst_dir_path}')
    return target_file


def compile_kernel_and_target(args: argparse.Namespace, host_obj_path, temp_dir):
    device_obj_path = compile_device_only(args, temp_dir)
    return link_host_device(args, host_obj_path, device_obj_path)


def clean_before_modify(temp_dir):
    src_directory = os.getcwd()
    keep_dirs = {'host', 'device'}
    # 遍历目录中的所有条目
    for entry in os.listdir(temp_dir):
        entry_path = os.path.join(temp_dir, entry)
        # 检查是否是文件或目录
        if os.path.isfile(entry_path):
            # 如果是文件，直接删除
            os.remove(entry_path)
            print(f"delete file: {entry_path}")
        else:
            # 如果是目录，检查是否需要保留
            if entry not in keep_dirs:
                shutil.rmtree(entry_path)
                print(f"delete dir: {entry_path}")
    os.chdir(src_directory)


def static_shape_kernel_proc(args: argparse.Namespace, temp_dir, tiling_repr=None):
    clean_before_modify(temp_dir)
    base_device_files = os.path.basename(args.device_files)
    kernel_file = os.path.join(temp_dir, "device", base_device_files)
    pattern = re.compile(r'^extern\s+"C"\s+__global__\s+__aicore__\s+void\s+(\w+)\s*\(([^)]*)\)\s*{')

    with open(kernel_file, 'r') as f:
        lines = f.readlines()

    result = []
    for line in lines:
        match = pattern.match(line)
        if not match:
            result.append(line)
            continue

        func_name = match.group(1)
        params_str = match.group(2).strip()
        if not params_str:
            result.append(line)
            continue

        params = [p.strip() for p in params_str.split(',')]
        if not params or params[-1] != 'AutofuseTilingData t':
            result.append(line)
            continue

        # 匹配到 AutofuseTilingData t 参数的 kernel 函数，进行静态 shape 优化：
        # 1. 将参数名 t 改为 param，避免与后续声明的 t 变量冲突
        # 2. 在函数体内插入 t 变量声明，用于存储静态 tiling 数据
        params[-1] = 'AutofuseTilingData param'
        new_params = ', '.join(params)
        new_line = f'extern "C" __global__ __aicore__ void {func_name}({new_params}) {{\n'
        result.append(new_line)
        if tiling_repr is None:
            result.append('  const AutofuseTilingData t;\n')
        else:
            result.append(f'  constexpr AutofuseTilingData t = {tiling_repr};\n')

    with open(kernel_file, 'w') as f:
        f.writelines(result)


def try_static_shape_compile(args: argparse.Namespace, temp_dir, so_path):
    if args.force_unknown:
        return False
    lib = ctypes.CDLL(so_path)
    lib.AutofuseIsStaticShape.argtypes = []
    lib.AutofuseIsStaticShape.restype = ctypes.c_bool
    if not bool(lib.AutofuseIsStaticShape()):
        return False
    print("static shape detected, recompile kernel with const tiling data")
    static_shape_kernel_proc(args, temp_dir)
    lib.GenConstTilingData.argtypes = [ctypes.c_char_p]
    lib.GenConstTilingData.restype = ctypes.c_char_p
    # 传入PGO Tiling调优结果文件
    config_file = ctypes.c_char_p(args.config_file.encode('utf-8'))
    result = lib.GenConstTilingData(config_file)
    const_tiling_data = result.decode('utf-8')
    tiling_data = os.path.join(temp_dir, "device", "autofuse_tiling_data.h")
    tiling_data_bak = os.path.join(temp_dir, "device", "autofuse_tiling_data_bak.h")
    shutil.copy(tiling_data, tiling_data_bak)
    with open(tiling_data, "w") as file:
        file.write(const_tiling_data)
    return True


def main(args):
    print("compile args:", args)
    src_directory = os.getcwd()
    print("current work dir: ", src_directory)

    # 切换到临时工作目录
    os.chdir(args.temp_dir)
    print("change work dir:", os.getcwd())

    if args.stage == 'host':
        host_obj_path = compile_host_only(args, args.temp_dir, use_asc=False)
        link_host_only(args, host_obj_path)
        return

    if args.stage == 'device':
        if args.tiling_repr is not None:
            print("process static shape kernel with tiling_repr")
            static_shape_kernel_proc(args, args.temp_dir, args.tiling_repr)
        host_obj_path = f"{args.host_files}.o"
    else: # all
        host_obj_path = compile_host_only(args, args.temp_dir)

    so_file = compile_kernel_and_target(args, host_obj_path, args.temp_dir)
    if args.tiling_repr is None:
        re_compile = try_static_shape_compile(args, args.temp_dir, so_file)
        if re_compile:
            compile_kernel_and_target(args, host_obj_path, args.temp_dir)

    # 拷贝so到目标目录
    dst_file = os.path.realpath(args.output_file)
    dst_dir_path = os.path.dirname(dst_file)
    if not os.path.exists(dst_dir_path):
        os.makedirs(dst_dir_path)

    shutil.copy(so_file, dst_file)
    print(f'copy file {so_file} to {dst_dir_path}')
    os.chdir(src_directory)
    return

def main_with_except(argv: List[str]):
    """Main process with except exceptions."""
    try:
        print("Enter main func")
        return main(argv)
    except ArgumentError as ex:
        print(f'error: check arguments error, {ex}')
        return False

if __name__ == "__main__":
    if not main_with_except(sys.argv[1:]):
        sys.exit(1)
