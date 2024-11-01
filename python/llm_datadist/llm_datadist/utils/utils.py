#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#-------------------------------------------------------------------
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

from functools import reduce


def check_inner(arg_name, arg_value, inner_class):
    for val in arg_value:
        if not isinstance(val, inner_class):
            raise TypeError(f"{arg_name} inner type only support {[inner_class]}, but got {format(type(val))}.")


def check_dict(arg_name, arg_value: dict, k_class, v_class, v_inner_class=None):
    for k, v in arg_value.items():
        if not isinstance(k, k_class):
            raise TypeError(
                f"{arg_name} dict key only support {k_class}, but got {format(type(k))}.")
        if not isinstance(v, v_class):
            raise TypeError(
                f"{arg_name} dict value only support {v_class}, but got {format(type(v))}.")
        elif v_inner_class is not None:
            check_inner("dict value", v, v_inner_class)


def check_isinstance(arg_name, arg_value, classes, inner_class=None, extra_fmt="", allow_none: bool = True):
    if allow_none and arg_value is None:
        return arg_value
    if not isinstance(classes, list):
        classes = [classes]
    check = False
    for clazz in classes:
        if isinstance(arg_value, clazz):
            if inner_class:
                check_inner(arg_name, arg_value, inner_class)
            check = True
            break
    if not check:
        raise TypeError(f"{extra_fmt}{arg_name} only support {[clazz.__name__ for clazz in classes]}, "
                        f"but got {format(type(arg_value))}.")
    return arg_value
