#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
#-------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import os
import sys
import platform
import logging
from pathlib import Path
import argparse
import queue
from concurrent.futures import ThreadPoolExecutor, wait, ALL_COMPLETED
from subprocess import run as shell_run
import time
from tbe.common.platform.platform_info import get_soc_spec, set_current_compile_soc_info

device_pool = queue.Queue()
device_count = 0


def initialize_device_pool() -> None:
    """初始化设备池"""
    global device_count
    ascend_device_id = os.environ.get("ASCEND_DEVICE_ID")
    if ascend_device_id is not None:
        device_id = int(ascend_device_id)
        device_count = 1
        device_pool.put(device_id)
        return
    visible_devices = os.environ.get("ASCEND_VISIBLE_DEVICES")
    if visible_devices:
        devices = visible_devices.split(',')
        for dev in devices:
            device_pool.put(int(dev))
        device_count = len(devices)
        return
    for i in range(8):
        device_count += 1
        device_pool.put(i)


def get_compile_concurrency(cli_max: int = 0) -> int:
    """获取编译并发数，优先使用命令行参数，否则按最大CPU数量并行，且不超过CPU数量"""
    cpu_count = os.cpu_count() or 1

    concurrency = cli_max if cli_max > 0 else cpu_count
    return concurrency


class PgoExecutor:
    def __init__(self, mspti_dir=None, soc_version="Ascend910B1"):
        self.ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
        self.arch = platform.machine()
        self.os_name = platform.system().lower()
        self.platform_dir = f"{self.arch}-{self.os_name}"

        self.ascend_dir = f"{self.ascend_home}/{self.platform_dir}"
        self._mspti_dir = mspti_dir or f"{self.ascend_home}/tools/mspti"
        set_current_compile_soc_info(soc_version, "VectorCore")
        self._vec_num = int(get_soc_spec('vector_core_cnt'))
        self._ub_size = int(get_soc_spec('ub_size'))

        self.base_cmd = [
            "g++", "-std=c++17", "-O2", "-fPIC"
        ]
        self.ascend_includes = [
            f"-I{self.ascend_dir}/include/",
            f"-I{self.ascend_dir}/include/experiment/runtime",
            f"-I{self.ascend_dir}/include/experiment/msprof"
        ]
        self.ascend_libs = [
            f"-L{self.ascend_dir}/lib64", "-lascendcl", "-lruntime"
        ]

        self._update_common_args()

    @property
    def mspti_dir(self):
        return self._mspti_dir

    @mspti_dir.setter
    def mspti_dir(self, value):
        self._mspti_dir = value
        self._update_common_args()

    def compile(self, src_file: str, run_pool: ThreadPoolExecutor) -> None:
        """编译指定的pgo.cpp文件"""
        output_file = os.path.join(os.path.dirname(src_file), "pgo")
        cmd = self.base_cmd + [src_file, "-o", output_file] + self.common_args
        logging.debug('编译命令：%s', ' '.join(map(str, cmd)))
        start_time = time.time()
        try:
            shell_run(cmd, check=True)
            run_pool.submit(self.run, output_file)
            logging.debug('编译成功，输出文件：%s', output_file)
        except Exception:
            logging.error('编译失败：%s', src_file)
        finally:
            end_time = time.time()
            logging.info('编译 %s 耗时 %.2f 秒', src_file, end_time - start_time)

    def run(self, case_path: str) -> None:
        """运行编译后的 pgo.py 文件"""
        device_id = device_pool.get()
        start_time = time.time()
        try:
            shell_run(
                [
                    case_path,
                    str(device_id),
                    str(self._vec_num),
                    str(self._ub_size)
                ],
                check=True,
                env={
                    "LD_PRELOAD": self._mspti_dir + "/lib64/libmspti.so",
                    **dict(os.environ)
                }
            )
        except Exception as e:
            logging.error('运行失败 %s: %s', case_path, e, exc_info=True)
        finally:
            end_time = time.time()
            logging.info('运行 %s 耗时 %.2f 秒', case_path, end_time - start_time)
            if device_id is not None:
                device_pool.put(device_id)

    def _update_common_args(self):
        """更新编译参数，确保使用最新的 mspti_dir"""
        self.mspti_includes = [
            f"-I{self._mspti_dir}/include"
        ]
        self.mspti_libs = [
            f"-L{self._mspti_dir}/lib64", "-lmspti"
        ]

        self.common_args = []
        self.common_args.extend(self.ascend_includes)
        self.common_args.extend(self.mspti_includes)
        self.common_args.extend(self.ascend_libs)
        self.common_args.extend(self.mspti_libs)


def find_pgo_cpp_files(search_path):
    """递归查找指定路径下所有以pgo.cpp结尾的文件"""
    pgo_files = []
    for file in Path(search_path).rglob('*pgo.cpp'):
        pgo_files.append(str(file))
    return pgo_files


def get_latest_kernel_meta_dir(base_path):
    """获取kernel_meta下最新的文件夹路径"""
    kernel_meta = Path(base_path) / "kernel_meta"
    if not kernel_meta.exists() or not kernel_meta.is_dir():
        logging.error("kernel_meta 文件夹不存在")
        return None
    subdirs = [d for d in kernel_meta.iterdir() if d.is_dir() and d.name.startswith("kernel_meta")]
    if not subdirs:
        logging.error("kernel_meta 下没有子文件夹")
        return None
    latest_dir = max(subdirs, key=lambda d: d.stat().st_mtime)
    return latest_dir


def get_src_files(args):
    """获取需要编译的pgo.cpp文件列表"""
    if args.path:
        search_path = args.path
        logging.debug('使用命令行参数指定路径：%s', search_path)
        return find_pgo_cpp_files(search_path)
    latest_dir = get_latest_kernel_meta_dir(os.getcwd())
    if latest_dir is None:
        return []
    logging.debug('使用 kernel_meta 下最新文件夹：%s', latest_dir)
    return find_pgo_cpp_files(latest_dir)


def run():
    if "ASCEND_HOME_PATH" not in os.environ:
        logging.error("错误: 请先设置CANN包环境变量:")
        logging.error("  source {cann-install-path}/ascend-toolkit/set_env.sh")
        logging.error("  或")
        logging.error("  source {cann-install-path}/latest/bin/set_env.sh")
        return
    parser = argparse.ArgumentParser(description="pgo for Ascend")
    parser.add_argument('--path', type=str, help='kernel_meta路径，默认为当前目录下的kernel_meta最新文件夹')
    parser.add_argument(
        "-c", "--max-compile", type=int, default=0,
        help="最大编译并发数(不超过CPU数量)"
    )
    parser.add_argument(
        "-r", "--max-run", type=int, default=8,
        help="最大调优并发数(默认8)"
    )
    parser.add_argument(
        "--mspti-dir", type=str, default=None,
        help="指定 mspti 目录（默认环境变量 ASCEND_HOME_PATH/tools/mspti）"
    )
    parser.add_argument(
        "--soc-version", type=str, default="Ascend910B1",
        help="指定 SoC 版本（默认 Ascend910B1）"
    )
    args = parser.parse_args()
    max_compile = get_compile_concurrency(args.max_compile)
    max_run = args.max_run

    src_files = get_src_files(args)
    if not src_files:
        logging.error("未找到任何 pgo.cpp 文件")
        return

    initialize_device_pool()

    if device_count != 8 and max_run > device_count:
        max_run = device_count

    logging.info('使用 %d 个设备进行PGO优化，并行度为 %d', device_count, max_run)

    executor = PgoExecutor(mspti_dir=args.mspti_dir, soc_version=args.soc_version)

    with ThreadPoolExecutor(max_workers=max_run) as run_pool:
        with ThreadPoolExecutor(max_workers=max_compile) as compile_pool:
            futures = [
                compile_pool.submit(executor.compile, src_file, run_pool)
                for src_file in src_files
            ]
            wait(futures, return_when=ALL_COMPLETED)
        run_pool.shutdown(wait=True)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
