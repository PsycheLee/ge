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
from typing import List, Optional, Sequence, Tuple

import numpy as np

import acl

from ge.graph import Tensor
from ge.graph.types import DataType, Format, Placement


ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEM_MALLOC_NORMAL_ONLY = 2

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


def _flatten_values(array: np.ndarray) -> List:
    if array.ndim == 0:
        return [array.item()]
    return array.reshape((-1,)).tolist()


def get_element_count(shape: Sequence[int]) -> int:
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


def _create_template_tensor(flat_values: List, data_type: DataType, shape: Sequence[int]) -> Tensor:
    return Tensor(flat_values, None, data_type, Format.FORMAT_ND, list(shape))


def create_device_input_tensor(values: List, data_type: DataType, shape: Sequence[int]) -> Tuple[bool, Optional[Tensor], int]:
    host_array = np.asarray(values, dtype=_numpy_dtype(data_type)).reshape(shape)
    size = host_array.nbytes
    host_bytes = host_array.tobytes()
    host_ptr = acl.util.bytes_to_ptr(host_bytes)
    device_ptr, ret = acl.rt.malloc(size, ACL_MEM_MALLOC_NORMAL_ONLY)
    if ret != 0:
        return False, None, 0
    ret = acl.rt.memcpy(device_ptr, size, host_ptr, size, ACL_MEMCPY_HOST_TO_DEVICE)
    if ret != 0:
        free_ret = acl.rt.free(device_ptr)
        if free_ret != 0:
            return False, None, 0
        return False, None, 0

    # tensor = _create_template_tensor(_flatten_values(host_array), data_type, shape)
    tensor = _create_template_tensor(None, data_type, shape)
    print("tensor 创建成功")
    # Tensor(flat_values, None, data_type, Format.FORMAT_ND, list(shape))
    if tensor.set_data(ctypes.c_void_p(device_ptr), size) is None:
        free_ret = acl.rt.free(device_ptr)
        if free_ret != 0:
            return False, None, 0
        return False, None, 0
    print("tensor set data 创建成功")
    if tensor.set_placement(Placement.PLACEMENT_DEVICE) is None:
        free_ret = acl.rt.free(device_ptr)
        if free_ret != 0:
            return False, None, 0
        return False, None, 0
    return True, tensor, device_ptr


def create_device_output_tensor(data_type: DataType, shape: Sequence[int]) -> Tuple[bool, Optional[Tensor], int]:
    size = get_element_count(shape) * get_data_type_size(data_type)
    if size == 0:
        return False, None, 0
    device_ptr, ret = acl.rt.malloc(size, ACL_MEM_MALLOC_NORMAL_ONLY)
    if ret != 0:
        return False, None, 0
    tensor = _create_template_tensor(None, data_type, shape)
    if tensor.set_data(ctypes.c_void_p(device_ptr), size) is None:
        acl.rt.free(device_ptr)
        return False, None, 0
    if tensor.set_placement(Placement.PLACEMENT_DEVICE) is None:
        acl.rt.free(device_ptr)
        return False, None, 0
    return True, tensor, device_ptr


def copy_device_output_to_host(device_outputs: List[Tensor]) -> Tuple[bool, List[Tensor]]:
    try:
        host_outputs = []
        for device_output in device_outputs:
            size = device_output.get_size()
            if size == 0:
                host_tensor = Tensor([], None, device_output.data_type, device_output.format, device_output.shape)
                if host_tensor.set_placement(Placement.PLACEMENT_HOST) is None:
                    return False, []
                host_outputs.append(host_tensor)
                continue

            shape = device_output.shape
            element_count = get_element_count(shape)
            data_type_size = get_data_type_size(device_output.data_type)
            if element_count == 0 or data_type_size == 0 or element_count * data_type_size != size:
                return False, []

            host_buffer = ctypes.create_string_buffer(size)
            host_ptr = ctypes.addressof(host_buffer)
            device_ptr = device_output.get_data_ptr()
            ret = acl.rt.memcpy(host_ptr, size, device_ptr, size, ACL_MEMCPY_DEVICE_TO_HOST)
            if ret != 0:
                return False, []

            host_array = np.frombuffer(host_buffer, dtype=_numpy_dtype(device_output.data_type), count=element_count)
            host_array = host_array.reshape(()) if len(shape) == 0 else host_array.reshape(shape)
            host_tensor = Tensor(
                _flatten_values(host_array),
                None,
                device_output.data_type,
                device_output.format,
                shape,
            )
            host_tensor.set_placement(Placement.PLACEMENT_HOST)
            host_outputs.append(host_tensor)
        return True, host_outputs
    except Exception:
        return False, []
