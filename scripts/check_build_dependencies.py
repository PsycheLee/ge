#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""检查构建依赖。"""

import argparse
import os
import sys
from typing import List, NamedTuple, Optional


class Receiver(NamedTuple):
    """消息接收器。"""
    err_msgs: List[str]


def read_pkg_version(recv: Receiver, ascend_install_path: str, name: str) -> Optional[str]:
    """读取包版本。"""
    filepath = os.path.join(ascend_install_path, 'share', 'info', name, 'version.info')
    if not os.path.isfile(filepath):
        recv.err_msgs.append(f'{filepath} does not exist in read_pkg_version!')
        return None

    with open(filepath, encoding='utf-8') as file:
        for line in file:
            if line.startswith('Version='):
                return line.strip().split('=', maxsplit=1)[1]

    recv.err_msgs.append(f'The version field was not found in {filepath} in read_pkg_version!')
    return None


def check_build_dep(version: str, dep_info: str) -> bool:
    """检查构建依赖。"""
    def split_version(version: str) -> List[int]:
        return [int(num) for num in version.split('.')]

    def check_ge(dep_info: str) -> bool:
        dep_parts = split_version(dep_info)
        for req, rel in zip(dep_parts, version_parts):
            if req > rel:
                return False
        return True

    def check_gt(dep_info: str) -> bool:
        dep_parts = split_version(dep_info)
        for req, rel in zip(dep_parts, version_parts):
            if req >= rel:
                return False
        return True

    def check_le(dep_info: str) -> bool:
        dep_parts = split_version(dep_info)
        for req, rel in zip(dep_parts, version_parts):
            if rel > req:
                return False
        return True

    def check_lt(dep_info: str) -> bool:
        dep_parts = split_version(dep_info)
        for req, rel in zip(dep_parts, version_parts):
            if rel >= req:
                return False
        return True

    def check_eq(dep_info: str) -> bool:
        dep_parts = split_version(dep_info)
        for req, rel in zip(dep_parts, version_parts):
            if req != rel:
                return False
        return True

    version_parts = split_version(version)

    if dep_info.startswith('>='):
        return check_ge(dep_info[2:])
    if dep_info.startswith('>'):
        return check_gt(dep_info[1:])
    if dep_info.startswith('<='):
        return check_le(dep_info[2:])
    if dep_info.startswith('<'):
        return check_lt(dep_info[1:])
    return check_eq(dep_info)


def check_build_deps(recv: Receiver, ascend_install_path: str, deps: list):
    """检查构建依赖。"""
    deps_iter = iter(deps)
    for dep_pkg in deps_iter:
        dep_info = next(deps_iter)
        version = read_pkg_version(recv, ascend_install_path, dep_pkg)
        if not version:
            continue
        if not check_build_dep(version, dep_info):
            err_msg = 'Check build dependency failed! ' \
                     f'Required {dep_pkg} version is {dep_info}, but {dep_pkg} version is {version}.'
            recv.err_msgs.append(err_msg)


def main():
    """主流程。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('ascend_install_path', help='Ascend install path.')
    parser.add_argument('deps', nargs='*', help='Dependency informations.')
    args = parser.parse_args()

    filename = os.path.basename(__file__)
    if len(args.deps) % 2 != 0:
        print(f'{filename}: error: The deps argument must contain an even number of elements!')
        return False

    recv = Receiver([])
    check_build_deps(recv, args.ascend_install_path, args.deps)

    if recv.err_msgs:
        for err_msg in recv.err_msgs:
            print(f'{filename}: error: {err_msg}')
        return False

    return True


if __name__ == '__main__':
    if not main():
        sys.exit(1)
