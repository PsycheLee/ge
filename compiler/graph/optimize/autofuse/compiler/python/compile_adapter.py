#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import sys
import json
import hashlib
import shutil
import tempfile
import argparse
import subprocess
import time
from typing import List
from autofuse import ascendc_compile
from autofuse.ascendc_compile import str2bool
import re

try:
    from tbe.common.buildcfg import get_current_build_config
except ImportError:
    def get_current_build_config(key):
        return ""

PYF_PATH = os.path.dirname(os.path.realpath(__file__))
ASCEND_PATH = os.getenv("ASCEND_HOME_PATH", "/home/zhangshengjie/Ascend/cann")

def camel_to_snake(camel_str):
    # 使用正则表达式匹配大写字母
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', camel_str)
    # 使用正则表达式匹配小写字母后跟大写字母的情况
    return re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1).lower()


def gen_valid_name(t_name):
    result = []
    last_was_underscore = False

    for c in t_name:
        if c.isalnum():
            result.append(c)
            last_was_underscore = False
        else:
            if not last_was_underscore:
                result.append('_')
                last_was_underscore = True

    ret_name = ''.join(result)

    # 删除开头的下划线
    if ret_name and ret_name[0] == '_':
        ret_name = ret_name[1:]

    # 如果以数字开头，添加前缀
    if ret_name and ret_name[0].isdigit():
        ret_name = "t_" + ret_name

    return ret_name


def parse_compile_args(argv: List[str]):
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_name', default='autofuse', type=str, help='Graph name.')
    parser.add_argument('--output_file', required=True, type=str, help='Destination directory.')
    parser.add_argument('--output_path', default='', type=str, help='Output directory.')
    parser.add_argument('--force_unknown', default=False, type=str2bool, help='force unknown shape.')
    parser.add_argument('--config_file', default='', type=str, help='PGO tiling config file after turning.')
    parser.add_argument('--soc_version', default='Ascend910B', type=str, help='chip soc version.')
    parser.add_argument('--compile_options', default='', type=str, help='Compile options of tiling and kernel.')
    parser.add_argument('--stable_solver_include_dir', default='', type=str, help='Stable solver include directory.')
    parser.add_argument('--stable_solver_lib', default='', type=str, help='Stable solver static library path.')
    parser.add_argument('--stable_version', default='', type=str, help='Stable solver version.')
    return parser.parse_args(argv)


def get_common_src_root(cache_dir: str) -> str:
    return os.path.join(cache_dir, "common_src")


def get_stable_solver_version_root(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_common_src_root(cache_dir), stable_version)


def get_stable_solver_root(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_stable_solver_version_root(cache_dir, stable_version), "solver")


def get_stable_solver_tmp_root(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_stable_solver_version_root(cache_dir, stable_version), f"solver.tmp.{os.getpid()}")


def get_stable_solver_include_dir_by_root(solver_root: str) -> str:
    return os.path.join(solver_root, "include")


def get_stable_solver_source_dir_by_root(solver_root: str) -> str:
    return os.path.join(solver_root, "src")


def get_stable_solver_object_dir_by_root(solver_root: str) -> str:
    return os.path.join(solver_root, "obj")


def get_stable_solver_lib_by_root(solver_root: str) -> str:
    return os.path.join(solver_root, "lib", "libatt_tiling_solver_stable.a")


def get_stable_solver_meta_file(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_stable_solver_root(cache_dir, stable_version), "stable.meta.json")


def get_stable_solver_include_dir(cache_dir: str, stable_version: str) -> str:
    return get_stable_solver_include_dir_by_root(get_stable_solver_root(cache_dir, stable_version))


def get_stable_solver_source_dir(cache_dir: str, stable_version: str) -> str:
    return get_stable_solver_source_dir_by_root(get_stable_solver_root(cache_dir, stable_version))


def get_stable_solver_object_dir(cache_dir: str, stable_version: str) -> str:
    return get_stable_solver_object_dir_by_root(get_stable_solver_root(cache_dir, stable_version))


def get_stable_solver_lib(cache_dir: str, stable_version: str) -> str:
    return get_stable_solver_lib_by_root(get_stable_solver_root(cache_dir, stable_version))

def get_stable_solver_soc_type(soc_version: str) -> str:
    if soc_version.startswith("Ascend910B") or soc_version.startswith("Ascend910_93"):
        return "dav-2201"
    if soc_version.startswith("Ascend950"):
        return "dav-3510"
    raise ValueError(f"Unsupported soc_version: {soc_version}")


def split_stable_solver_files(stable_solver_files):
    if stable_solver_files is None:
        return {}, {}
    include_files = {}
    source_files = {}
    for file_name, content in stable_solver_files.items():
        if file_name.endswith(".h") or file_name.endswith(".hpp"):
            include_files[file_name] = content
        elif file_name.endswith(".cpp") or file_name.endswith(".cc"):
            source_files[file_name] = content
    return include_files, source_files


def normalize_compile_options(compile_options: str) -> str:
    return " ".join(str(compile_options).split())


def get_stable_generator_sources():
    repo_root = os.path.abspath(os.path.join(PYF_PATH, "..", "..", "..", "..", "..", ".."))
    whitelist = [
        "compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h",
        "compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp",
        "compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code.h",
    ]
    sources = {}
    for rel_path in whitelist:
        abs_path = os.path.join(repo_root, rel_path)
        if not os.path.exists(abs_path):
            continue
        with open(abs_path, "r") as file:
            sources[rel_path] = file.read()
    return sources


def compute_stable_solver_version(stable_solver_files, soc_version: str,
                                  compile_options: str = "", compiler_id: str = "",
                                  abi_tag: str = "", generator_sources=None) -> str:
    stable_payload = {
        "soc_version": soc_version,
        "compile_options": normalize_compile_options(compile_options),
        "compiler_id": compiler_id,
        "abi_tag": abi_tag,
        "stable_solver_files": {key: stable_solver_files[key] for key in sorted(stable_solver_files.keys())},
        "generator_sources": generator_sources if generator_sources is not None else get_stable_generator_sources(),
    }
    digest = hashlib.sha256(json.dumps(stable_payload, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return f"stable_solver_v_{digest}"


def resolve_stable_solver_version(stable_version: str, stable_solver_files,
                                  soc_version: str, compile_options: str = "",
                                  compiler_id: str = "", abi_tag: str = "",
                                  generator_sources=None) -> str:
    if stable_version:
        return stable_version
    if not stable_solver_files:
        return ""
    return compute_stable_solver_version(stable_solver_files, soc_version, compile_options,
                                         compiler_id, abi_tag, generator_sources)


def write_stable_solver_files(solver_root: str, stable_solver_files):
    include_files, source_files = split_stable_solver_files(stable_solver_files)
    include_dir = get_stable_solver_include_dir_by_root(solver_root)
    source_dir = get_stable_solver_source_dir_by_root(solver_root)
    os.makedirs(include_dir, exist_ok=True)
    os.makedirs(source_dir, exist_ok=True)
    for file_name, content in include_files.items():
        generate_file(include_dir, file_name, content)
    for file_name, content in source_files.items():
        generate_file(source_dir, file_name, content)
    return include_files, source_files


def compile_stable_solver_objects(solver_root: str, source_files,
                                 soc_version: str, compile_options: str = ""):
    if not source_files:
        return
    source_dir = get_stable_solver_source_dir_by_root(solver_root)
    include_dir = get_stable_solver_include_dir_by_root(solver_root)
    object_dir = get_stable_solver_object_dir_by_root(solver_root)
    os.makedirs(object_dir, exist_ok=True)
    soc_type = get_stable_solver_soc_type(soc_version)
    bisheng = f"{ASCEND_PATH}/tools/bisheng_compiler/bin/bisheng"
    for file_name in source_files.keys():
        source_path = os.path.join(source_dir, file_name)
        obj_name = os.path.splitext(file_name)[0] + ".o"
        object_path = os.path.join(object_dir, obj_name)
        compile_cmd = [
            bisheng,
            "-I", include_dir,
            "-fPIC", f"--npu-arch={soc_type}", "-O2", "-fno-common", "-Wextra", "-Wfloat-equal", "-fvisibility=default",
            "-D", "LOG_CPP",
        ]
        if compile_options:
            compile_cmd.extend(compile_options.split())
        compile_cmd.extend(["-o", object_path, "-c", "-x", "asc", source_path])
        subprocess.run(compile_cmd, check=True)


def archive_stable_solver_library(solver_root: str):
    object_dir = get_stable_solver_object_dir_by_root(solver_root)
    object_files = [os.path.join(object_dir, name) for name in os.listdir(object_dir) if name.endswith(".o")]
    if not object_files:
        raise RuntimeError("No object files generated for stable solver")
    lib_path = get_stable_solver_lib_by_root(solver_root)
    os.makedirs(os.path.dirname(lib_path), exist_ok=True)
    archive_cmd = ["ar", "rcs", lib_path] + object_files
    subprocess.run(archive_cmd, check=True)


def write_stable_solver_meta(cache_dir: str, stable_version: str, stable_solver_files,
                             soc_version: str, compile_options: str = ""):
    meta = {
        "stable_version": stable_version,
        "soc_version": soc_version,
        "compile_options": compile_options,
        "generated_files": sorted(stable_solver_files.keys()) if stable_solver_files else [],
        "library_path": get_stable_solver_lib(cache_dir, stable_version),
    }
    with open(get_stable_solver_meta_file(cache_dir, stable_version), "w") as file:
        json.dump(meta, file, indent=2, sort_keys=True)


def build_stable_solver_library(cache_dir: str, stable_version: str, stable_solver_files,
                                soc_version: str, compile_options: str = ""):
    solver_tmp_root = get_stable_solver_tmp_root(cache_dir, stable_version)
    if os.path.exists(solver_tmp_root):
        shutil.rmtree(solver_tmp_root)
    include_files, source_files = write_stable_solver_files(solver_tmp_root, stable_solver_files)
    if not include_files or not source_files:
        raise RuntimeError("stable_solver_files missing headers or sources")
    compile_stable_solver_objects(solver_tmp_root, source_files, soc_version, compile_options)
    archive_stable_solver_library(solver_tmp_root)
    solver_root = get_stable_solver_root(cache_dir, stable_version)
    if os.path.exists(solver_root):
        shutil.rmtree(solver_root)
    os.replace(solver_tmp_root, solver_root)
    write_stable_solver_meta(cache_dir, stable_version, stable_solver_files, soc_version, compile_options)


def get_stable_solver_ready_flag(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_stable_solver_root(cache_dir, stable_version), "stable.ready")


def get_stable_solver_failed_flag(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_stable_solver_root(cache_dir, stable_version), "stable.failed")


def get_stable_solver_lock_file(cache_dir: str, stable_version: str) -> str:
    return os.path.join(get_stable_solver_root(cache_dir, stable_version), "build.lock")


def ensure_stable_solver_layout(cache_dir: str, stable_version: str):
    if not cache_dir or not stable_version:
        return
    os.makedirs(get_stable_solver_include_dir(cache_dir, stable_version), exist_ok=True)
    os.makedirs(os.path.dirname(get_stable_solver_lib(cache_dir, stable_version)), exist_ok=True)


def is_stable_solver_ready(cache_dir: str, stable_version: str) -> bool:
    if not cache_dir or not stable_version:
        return False
    return os.path.exists(get_stable_solver_ready_flag(cache_dir, stable_version))


def mark_stable_solver_ready(cache_dir: str, stable_version: str):
    ensure_stable_solver_layout(cache_dir, stable_version)
    ready_flag = get_stable_solver_ready_flag(cache_dir, stable_version)
    failed_flag = get_stable_solver_failed_flag(cache_dir, stable_version)
    with open(ready_flag, "w") as file:
        file.write("ready\n")
    if os.path.exists(failed_flag):
        os.remove(failed_flag)


def mark_stable_solver_failed(cache_dir: str, stable_version: str, reason: str = ""):
    ensure_stable_solver_layout(cache_dir, stable_version)
    failed_flag = get_stable_solver_failed_flag(cache_dir, stable_version)
    ready_flag = get_stable_solver_ready_flag(cache_dir, stable_version)
    with open(failed_flag, "w") as file:
        file.write((reason or "failed") + "\n")
    if os.path.exists(ready_flag):
        os.remove(ready_flag)


def wait_stable_solver_artifact(cache_dir: str, stable_version: str,
                                timeout_sec: float = 30.0, interval_sec: float = 0.1):
    deadline = time.time() + timeout_sec
    failed_flag = get_stable_solver_failed_flag(cache_dir, stable_version)
    while time.time() < deadline:
        if is_stable_solver_ready(cache_dir, stable_version):
            return
        if os.path.exists(failed_flag):
            with open(failed_flag, "r") as file:
                reason = file.read().strip()
            raise RuntimeError(reason or "stable solver build failed")
        time.sleep(interval_sec)
    raise TimeoutError(f"wait stable solver artifact timeout: {stable_version}")


def acquire_stable_solver_lock(cache_dir: str, stable_version: str) -> str:
    ensure_stable_solver_layout(cache_dir, stable_version)
    lock_file = get_stable_solver_lock_file(cache_dir, stable_version)
    fd = os.open(lock_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "w") as file:
            file.write(str(os.getpid()) + "\n")
    except Exception:
        os.close(fd)
        raise
    return lock_file


def release_stable_solver_lock(lock_file: str):
    if lock_file and os.path.exists(lock_file):
        os.remove(lock_file)


def prepare_stable_solver_artifact(cache_dir: str, stable_version: str, stable_solver_files=None,
                                   soc_version: str = "Ascend910B", compile_options: str = ""):
    stable_version = resolve_stable_solver_version(stable_version, stable_solver_files, soc_version, compile_options)
    if not cache_dir or not stable_version:
        return stable_version
    ensure_stable_solver_layout(cache_dir, stable_version)
    if is_stable_solver_ready(cache_dir, stable_version):
        return stable_version
    lock_file = get_stable_solver_lock_file(cache_dir, stable_version)
    if os.path.exists(lock_file):
        wait_stable_solver_artifact(cache_dir, stable_version)
        return stable_version
    if not stable_solver_files:
        return stable_version
    lock_file = acquire_stable_solver_lock(cache_dir, stable_version)
    try:
        build_stable_solver_library(cache_dir, stable_version, stable_solver_files, soc_version, compile_options)
        mark_stable_solver_ready(cache_dir, stable_version)
    except Exception as err:
        mark_stable_solver_failed(cache_dir, stable_version, str(err))
        raise
    finally:
        release_stable_solver_lock(lock_file)
    return stable_version


def append_stable_solver_args(argv: List[str], cache_dir: str, stable_version: str,
                              stable_solver_files=None, soc_version: str = "Ascend910B",
                              compile_options: str = ""):
    stable_version = prepare_stable_solver_artifact(cache_dir, stable_version, stable_solver_files,
                                                    soc_version, compile_options)
    if not cache_dir or not stable_version:
        return
    argv.extend(["--stable_solver_include_dir", get_stable_solver_include_dir(cache_dir, stable_version)])
    argv.extend(["--stable_solver_lib", get_stable_solver_lib(cache_dir, stable_version)])
    argv.extend(["--stable_version", stable_version])


def prepare_inductor_stable_solver_artifact(stable_solver_files=None, soc_version: str = "Ascend910B",
                                            compile_options: str = ""):
    cache_dir = os.getenv("AUTOFUSE_STABLE_CACHE_DIR", "") or get_current_build_config("kernel_meta_parent_dir")
    return prepare_stable_solver_artifact(cache_dir, "", stable_solver_files, soc_version, compile_options)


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


def get_pgo_topn():
    default_topn = 5
    dfx_dict = get_dfx_env_result()
    topn_str = dfx_dict.get('autofuse_pgo_topn', str(default_topn))
    try:
        topn = int(topn_str)
        if topn < 0:
            return default_topn
        return topn
    except ValueError:
        return default_topn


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


def get_stable_solver_cache_dir(args, temp_dir):
    cache_dir = os.getenv("AUTOFUSE_STABLE_CACHE_DIR", "")
    if cache_dir:
        return cache_dir
    cache_dir = get_current_build_config("kernel_meta_parent_dir")
    return cache_dir or temp_dir


def resolve_default_stable_solver_version(cache_dir: str) -> str:
    if not cache_dir:
        return ""
    common_src_root = get_common_src_root(cache_dir)
    if not os.path.isdir(common_src_root):
        return ""
    stable_versions = []
    for entry in os.listdir(common_src_root):
        if not entry.startswith("stable_solver_v_"):
            continue
        if is_stable_solver_ready(cache_dir, entry):
            stable_versions.append(entry)
    if len(stable_versions) > 1:
        raise RuntimeError("Multiple ready stable solver versions found in common_src")
    return stable_versions[0] if stable_versions else ""


def compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv: List[str], stable_solver_files=None):
    print("创建临时目录路径：", temp_dir)
    args = parse_compile_args(argv)

    args.graph_name = camel_to_snake(gen_valid_name(args.graph_name))
    cache_dir = get_stable_solver_cache_dir(args, temp_dir)
    resolved_stable_version = resolve_stable_solver_version(args.stable_version, stable_solver_files,
                                                            args.soc_version, args.compile_options)
    if not resolved_stable_version and stable_solver_files is None:
        resolved_stable_version = resolve_default_stable_solver_version(cache_dir)
    if resolved_stable_version:
        append_stable_solver_args(argv, cache_dir, resolved_stable_version, stable_solver_files,
                                  args.soc_version, args.compile_options)

    generate_file(os.path.join(temp_dir, "host"), "autofuse_tiling_data.h", tiling_def)
    generate_file(os.path.join(temp_dir, "host"), args.graph_name + "_tiling_func.cpp", host_tiling)
    generate_file(os.path.join(temp_dir, "device"), "autofuse_tiling_data.h", tiling_def)
    generate_file(os.path.join(temp_dir, "device"), args.graph_name + "_op_kernel.cpp", op_kernel)

    argv.extend(["--host_files", os.path.join(temp_dir, "host") + "/" + args.graph_name + "_tiling_func.cpp"])
    argv.extend(["--device_files", os.path.join(temp_dir, "device") + "/" + args.graph_name + "_op_kernel.cpp"])

    ascendc_compile.main(argv, temp_dir)


def jit_compile(tiling_def, host_tiling, op_kernel, argv: List[str], stable_solver_files=None):
    args = parse_compile_args(argv)
    if args.output_path != '':
        compile_inner(tiling_def, host_tiling, op_kernel, args.output_path, argv, stable_solver_files)
        return

    compile_debug = get_debug_flag()
    if not compile_debug:
        with tempfile.TemporaryDirectory() as temp_dir:
            compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv, stable_solver_files)
    else:
        temp_dir = tempfile.mkdtemp()
        compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv, stable_solver_files)


def extract_time(line):
    try:
        time_str = line.split('#')[-1].strip()
        if time_str == '1.79769e+308': # 采样失败的返回值
            return float('inf')
        return float(time_str)
    except (ValueError, IndexError):
        return float('inf')


def pgo_get_top_result(search_path, top_n=5):
    with open(search_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip()]

    if not lines:
        return None, None, None

    origin_line = lines[-1]
    solution_set_line = lines[:-1]

    sorted_lines = sorted(solution_set_line, key=extract_time)
    if top_n == 0 or top_n > len(sorted_lines):
        top_lines = sorted_lines
    else:
        top_lines = sorted_lines[:top_n]

    return top_lines, origin_line, top_n


def pgo_write_config(config_path, tiling_data, is_last_result=False):
    # 写入配置文件
    # 只有调优结束后，才写1标记内存复用，否则写0强制每次读文件
    with open(config_path, 'w') as file:
        if is_last_result:
            file.write(f'1\n')
        else:
            file.write(f'0\n')
        file.write(f"{tiling_data}\n")
        file.flush()


def pgo_generate_config(search_path, config_path, topn=5):
    with open(search_path, 'r') as file:
        lines = [line.strip() for line in file if line.strip()]

    target_lines = lines[-(topn + 1):]

    result = min(target_lines, key=extract_time)
    if extract_time(result) == float('inf'):
        result = lines[-1]
    pgo_write_config(config_path, result, is_last_result=True)