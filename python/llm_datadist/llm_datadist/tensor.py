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

import os
from typing import Union, List, Tuple
import numpy as np
from .utils import utils
from . import data_type, metadef_wrapper

metadef_wrapper.init_datatype_manager({metadef_wrapper.DataType.DT_FLOAT: np.array([], np.float32),
                                       metadef_wrapper.DataType.DT_FLOAT16: np.array([], np.float16),
                                       metadef_wrapper.DataType.DT_BF16: np.array([], np.float16),
                                       metadef_wrapper.DataType.DT_INT8: np.array([], np.int8),
                                       metadef_wrapper.DataType.DT_INT16: np.array([], np.int16),
                                       metadef_wrapper.DataType.DT_UINT16: np.array([], np.uint16),
                                       metadef_wrapper.DataType.DT_UINT8: np.array([], np.uint8),
                                       metadef_wrapper.DataType.DT_INT32: np.array([], np.int32),
                                       metadef_wrapper.DataType.DT_INT64: np.array([], np.int64),
                                       metadef_wrapper.DataType.DT_UINT32: np.array([], np.uint32),
                                       metadef_wrapper.DataType.DT_UINT64: np.array([], np.uint64),
                                       metadef_wrapper.DataType.DT_BOOL: np.array([], np.bool_),
                                       metadef_wrapper.DataType.DT_DOUBLE: np.array([], np.double)
                                       })


class TensorDesc(object):
    def __init__(self, dtype: data_type.DataType, shape: Union[List[int], Tuple[int]]):
        """
        初始化
        Args:
            dtype: 数据类型
            shape: 数据维度信息
        """
        utils.check_isinstance("dtype", dtype, data_type.DataType)
        utils.check_isinstance("shape", shape, [list, tuple], int)
        self._dtype = dtype
        self._shape = list(shape)

    @property
    def dtype(self):
        return self._dtype

    @property
    def shape(self):
        return self._shape

    def __str__(self):
        return f"TensorDesc(dtype={str(self.dtype)}, shape={str(self.shape)})"


class Tensor(object):
    def __init__(self, data, tensor_desc: TensorDesc = None):
        """
        初始化
        Args:
            data: 数据
            tensor_desc: 描述信息
        """
        utils.check_isinstance("data", data, [np.ndarray, Tensor, metadef_wrapper.Tensor_])
        utils.check_isinstance("tensor_desc", tensor_desc, TensorDesc)
        if isinstance(data, Tensor):
            self._tensor_desc = data._tensor_desc
            self._impl = data._impl.clone()
        elif isinstance(data, metadef_wrapper.Tensor_):
            # inner call
            self._impl = data
            self._tensor_desc = TensorDesc(data_type.get_python_dtype_from_wrapper_dtype(data.get_dtype()),
                                           data.get_shape())
        else:
            self._init_by_ndarray(data, tensor_desc)

    def _init_by_ndarray(self, data: np.ndarray, tensor_desc: TensorDesc = None):
        if tensor_desc:
            if list(data.shape) != tensor_desc.shape:
                raise RuntimeError(
                    f"The shape of data:{data.shape} is not same as tensor_desc shape:{tensor_desc.shape}")
            desc_np_dtype = data_type.dtype_to_np_dtype.get(tensor_desc.dtype)
            if data.dtype != desc_np_dtype:
                raise RuntimeError(
                    f"The dtype of data:{data.dtype} is not same as tensor_desc dtype:{tensor_desc.dtype}")
        else:
            if data.dtype not in data_type.valid_np_dtypes and not self._is_origin_dtype_str(data.dtype):
                raise RuntimeError(
                    f"The dtype of data:{data.dtype} is not valid, only support {data_type.valid_np_dtypes}")
        if tensor_desc:
            self._tensor_desc = tensor_desc
        elif self._is_origin_dtype_str(data.dtype):
            self._tensor_desc = TensorDesc(data_type.DataType.DT_STRING, list(data.shape))
        else:
            self._tensor_desc = TensorDesc(data_type.np_dtype_to_dtype[data.dtype], list(data.shape))
        if self._is_origin_dtype_str(data.dtype):
            data = self._convert_raw_str_data(data)
        self._impl = metadef_wrapper.Tensor_(data, data_type.python_dtype_2_dwrapper_dtype.get(self._tensor_desc.dtype),
                                             list(self._tensor_desc.shape))

    def _is_origin_dtype_str(self, dtype):
        return np.issubdtype(dtype, np.str_) or np.issubdtype(dtype, np.string_)

    def _is_inner_dtype_str(self):
        return self._tensor_desc is not None and self._tensor_desc.dtype == data_type.DataType.DT_STRING

    def _convert_raw_str_data(self, data):
        format_data = data.astype(np.string_)
        end_point = '\0'.encode('ascii', errors='ignore')
        new_data = np.char.add(format_data, end_point)
        return new_data

    def numpy(self, copy=False):
        """
        获取数据的numpy表示
        Args:
            copy: 是否复制

        Returns:
            数据的numpy表示
        """
        utils.check_isinstance("copy", copy, bool)
        if self._is_inner_dtype_str():
            if not copy:
                raise RuntimeError("String tensor only support when param copy is True.")
            return np.array(self._impl.get_string_tensor()).reshape(self._impl.get_shape())
        ret = np.array(self._impl, copy=copy)
        return ret

    @property
    def impl_tensor(self):
        return self._impl

    def __str__(self):
        return f"Tensor({self.numpy(True if self._is_inner_dtype_str() else False)},tensor_desc={self._tensor_desc})"
