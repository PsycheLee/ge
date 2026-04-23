#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use
# this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
# KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse


class CompileError(Exception):
    """编译失败异常"""
    pass


def str2bool(v):
    v_lower = v.lower()
    if v_lower in ['true', '1', 'yes', 'y']:
        return True
    elif v_lower in ['false', '0', 'no', 'n']:
        return False
    else:
        raise ValueError(f"Invalid boolean value: '{v}'")


def create_base_parser():
    """创建基础参数解析器，包含公共参数"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_name', default='autofuse', type=str, help='Graph name.')
    parser.add_argument('--output_file', required=True, type=str, help='Destination directory.')
    parser.add_argument('--output_path', default='', type=str, help='Output directory.')
    parser.add_argument('--force_unknown', default=False, type=str2bool, help='force unknown shape.')
    parser.add_argument('--config_file', default='', type=str, help='PGO tiling config file after turning.')
    parser.add_argument('--soc_version', default='Ascend910B', type=str, help='chip soc version.')
    parser.add_argument('--compile_options', default='', type=str, help='Compile options of tiling and kernel.')
    parser.add_argument('--host_files_path', default=None, type=str, help='Specify the directory of host outputs.')
    return parser


def add_host_args(parser):
    """添加 host 编译相关参数"""
    parser.add_argument('--host_files', type=str, required=True, help='Host file name.')
    return parser


def add_device_args(parser):
    """添加 device 编译相关参数"""
    parser.add_argument('--device_files', type=str, default=None, help='Device file name.')
    parser.add_argument('--lib_type', default='SHARED', type=str, help='Generate lib type.')
    parser.add_argument('--job', type=str, help='Jobs num.')
    return parser


def parse_compile_adapter_args(argv):
    """compile_adapter.py 专用参数解析"""
    parser = create_base_parser()
    return parser.parse_args(argv)


def parse_ascendc_compile_args(argv):
    """ascendc_compile.py 专用参数解析"""
    parser = create_base_parser()
    parser = add_host_args(parser)
    parser = add_device_args(parser)
    return parser.parse_args(argv)