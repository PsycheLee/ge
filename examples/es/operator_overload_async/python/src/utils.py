#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import ctypes
import pickle
from typing import List

import numpy as np

import acl

from ge.graph import Tensor
from ge.graph.types import DataType, Format, Placement


_NP_DTYPE_MAP = {
    DataType.DT_FLOAT: np.float32,
    DataType.DT_INT32: np.int32,
    DataType.DT_INT64: np.int64,
}

_DATA_TYPE_SIZE_MAP = {
    DataType.DT_FLOAT: ctypes.sizeof(ctypes.c_float),
    DataType.DT_INT32: ctypes.sizeof(ctypes.c_int32),
    DataType.DT_INT64: ctypes.sizeof(ctypes.c_int64),
}


def _numpy_dtype(data_type: DataType):
    if data_type not in _NP_DTYPE_MAP:
        raise TypeError(f"Unsupported data type: {data_type}")
    return _NP_DTYPE_MAP[data_type]


def get_element_count(shape) -> int:
    if shape is None or len(shape) == 0:
        return 1

    count = 1
    for dim in shape:
        if dim <= 0:
            return 0
        count *= dim
    return count


def get_data_type_size(data_type: DataType) -> int:
    return _DATA_TYPE_SIZE_MAP.get(data_type, 0)


def create_device_input_tensor(values: list, data_type: DataType, shape: list):
    element_count = get_element_count(shape)
    data_type_size = get_data_type_size(data_type)
    size = element_count * data_type_size
    device_ptr = acl.rt.malloc(size, acl.ACL_MEM_MALLOC_NORMAL_ONLY)
    acl.rt.memcpy(device_ptr, size, pickle.dumps(values), size, "RT_MEMCPY_HOST_TO_DEVICE")

    tensor = Tensor(values, None, data_type, Format.FORMAT_ND, shape)
    tensor.set_data(device_ptr, size).set_placement(Placement.PLACEMENT_DEVICE)
    return tensor, device_ptr

def copy_device_output_to_host(device_outputs: List[Tensor]):
    host_outputs = []
    host_ptrs = []
    for device_output in device_outputs:
        size = device_output.get_size()
        host_ptr = acl.rt.malloc_host(size)
        host_ptrs.append(host_ptr)
        acl.rt.memcpy(host_ptr, size, device_output.data, size, "RT_MEMCPY_DEVICE_TO_HOST")

        host_output = Tensor(device_output.data, None, device_output.data_type, device_output.format, device_output.shape)
        host_output.set_data(host_ptr, size).set_placement(Placement.PLACEMENT_HOST)
        host_outputs.append(host_output)
    return host_outputs, host_ptrs
