#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import ctypes
import os

# 基础库
BASE_LIB_NAME = "libeager_style_graph_builder_base.so"
# 生成的esb api的库（可能不存在）
GENERATED_LIB_NAME = "libeager_style_generated.so"

# 尝试在当前文件同目录加载基础库
_dir = os.path.dirname(os.path.abspath(__file__))
_base_so_path = os.path.join(_dir, BASE_LIB_NAME)

if os.path.exists(_base_so_path):
    _esb_lib = ctypes.CDLL(_base_so_path)
else:
    # 回退到依赖库搜索路径
    _esb_lib = ctypes.CDLL(BASE_LIB_NAME)

esb_lib = _esb_lib
if esb_lib is None:
    raise RuntimeError(f"Failed to load {BASE_LIB_NAME}")

# 尝试在当前py的安装路径下，加载生成的es api的C库
_generated_so_path = os.path.join(_dir, GENERATED_LIB_NAME)
esb_generated_lib = None
_generated_lib_available = False

if os.path.exists(_generated_so_path):
    try:
        esb_generated_lib = ctypes.CDLL(_generated_so_path)
        _generated_lib_available = True
    except Exception as e:
        print(f"Warning: Failed to load {GENERATED_LIB_NAME}: {e}")
        _generated_lib_available = False
else:
    # 尝试在系统LD路径下查找
    try:
        esb_generated_lib = ctypes.CDLL(GENERATED_LIB_NAME)
        _generated_lib_available = True
    except Exception as e:
        print(f"Warning: Failed to load {GENERATED_LIB_NAME}: {e}")
        _generated_lib_available = False

# 常用C类型别名
c_void_p = ctypes.c_void_p
c_char_p = ctypes.c_char_p
c_int = ctypes.c_int
c_int32 = ctypes.c_int32
c_int64 = ctypes.c_int64
c_float = ctypes.c_float
c_bool = ctypes.c_bool
c_uint32 = ctypes.c_uint32
c_uint64 = ctypes.c_uint64
c_double = ctypes.c_double


# C结构体定义
class EsCTensorHolder(ctypes.Structure):
    """C层 struct EsCTensorHolder"""
    pass


class EsCGraphBuilder(ctypes.Structure):
    """C层 struct EsCGraphBuilder"""
    pass

class EsCGraph(ctypes.Structure):
    """C层 struct EsCGraph"""
    pass
class EsCTensor(ctypes.Structure):
    """C层 struct EsCTensor"""
    pass

# 指针类型定义
EsCTensorHolderPtr = ctypes.POINTER(EsCTensorHolder)
EsCGraphBuilderPtr = ctypes.POINTER(EsCGraphBuilder)
EsCTensorPtr = ctypes.POINTER(EsCTensor)

# ============ GraphBuilder C API ============
# 创建/销毁
esb_lib.EsCreateGraphBuilder.restype = EsCGraphBuilderPtr
esb_lib.EsCreateGraphBuilder.argtypes = [c_char_p]

esb_lib.EsDestroyGraphBuilder.restype = None
esb_lib.EsDestroyGraphBuilder.argtypes = [EsCGraphBuilderPtr]

# 图输入创建
esb_lib.EsCreateGraphInputWithDetails.restype = EsCTensorHolderPtr
esb_lib.EsCreateGraphInputWithDetails.argtypes = [EsCGraphBuilderPtr, c_int64, c_char_p, c_char_p, c_int, c_int,
                                                  ctypes.POINTER(c_int64), c_int64]

esb_lib.EsCreateGraphInput.restype = EsCTensorHolderPtr
esb_lib.EsCreateGraphInput.argtypes = [EsCGraphBuilderPtr, c_int64]

# 常量创建 - 根据 esb_funcs.h 中的实际接口定义
esb_lib.EsCreateConstInt64.restype = EsCTensorHolderPtr
esb_lib.EsCreateConstInt64.argtypes = [EsCGraphBuilderPtr, ctypes.POINTER(c_int64), ctypes.POINTER(c_int64), c_int64]

esb_lib.EsCreateConstFloat.restype = EsCTensorHolderPtr
esb_lib.EsCreateConstFloat.argtypes = [EsCGraphBuilderPtr, ctypes.POINTER(c_float), ctypes.POINTER(c_int64), c_int64]

esb_lib.EsCreateConstUInt64.restype = EsCTensorHolderPtr
esb_lib.EsCreateConstUInt64.argtypes = [EsCGraphBuilderPtr, ctypes.POINTER(c_uint64), ctypes.POINTER(c_int64), c_int64]

esb_lib.EsCreateConstInt32.restype = EsCTensorHolderPtr
esb_lib.EsCreateConstInt32.argtypes = [EsCGraphBuilderPtr, ctypes.POINTER(c_int32), ctypes.POINTER(c_int64), c_int64]

esb_lib.EsCreateConstUInt32.restype = EsCTensorHolderPtr
esb_lib.EsCreateConstUInt32.argtypes = [EsCGraphBuilderPtr, ctypes.POINTER(c_uint32), ctypes.POINTER(c_int64), c_int64]

# 向量和标量创建
esb_lib.EsCreateVectorInt64.restype = EsCTensorHolderPtr
esb_lib.EsCreateVectorInt64.argtypes = [EsCGraphBuilderPtr, ctypes.POINTER(c_int64), c_int64]

esb_lib.EsCreateScalarInt64.restype = EsCTensorHolderPtr
esb_lib.EsCreateScalarInt64.argtypes = [EsCGraphBuilderPtr, c_int64]

esb_lib.EsCreateScalarInt32.restype = EsCTensorHolderPtr
esb_lib.EsCreateScalarInt32.argtypes = [EsCGraphBuilderPtr, c_int32]

esb_lib.EsCreateScalarFloat.restype = EsCTensorHolderPtr
esb_lib.EsCreateScalarFloat.argtypes = [EsCGraphBuilderPtr, c_float]

# 变量创建
esb_lib.EsCreateVariable.restype = EsCTensorHolderPtr
esb_lib.EsCreateVariable.argtypes = [EsCGraphBuilderPtr, c_int32, c_char_p]

# 图构建
esb_lib.EsBuildGraph.restype = c_void_p
esb_lib.EsBuildGraph.argtypes = [EsCGraphBuilderPtr]

# 获取拥有者
esb_lib.EsGetProducer.restype = c_void_p
esb_lib.EsGetProducer.argtypes = [EsCTensorHolderPtr]

# 获取构建器
esb_lib.EsGetOwnerBuilder.restype = EsCGraphBuilderPtr
esb_lib.EsGetOwnerBuilder.argtypes = [EsCTensorHolderPtr]

# ============ TensorHolder C API ============
# 数据类型和格式设置
esb_lib.EsSetDataType.restype = c_uint32
esb_lib.EsSetDataType.argtypes = [EsCTensorHolderPtr, c_int]

esb_lib.EsSetFormat.restype = c_uint32
esb_lib.EsSetFormat.argtypes = [EsCTensorHolderPtr, c_int]

# 形状设置
esb_lib.EsSetShape.restype = c_uint32
esb_lib.EsSetShape.argtypes = [EsCTensorHolderPtr, ctypes.POINTER(c_int64), c_int64]

# 图输出设置
esb_lib.EsSetGraphOutput.restype = c_uint32
esb_lib.EsSetGraphOutput.argtypes = [EsCTensorHolderPtr, c_int64]

# ============ 属性设置 API ============
# 图属性设置
esb_lib.EsSetInt64AttrForGraph.restype = c_uint32
esb_lib.EsSetInt64AttrForGraph.argtypes = [EsCGraphBuilderPtr, c_char_p, c_int64]

esb_lib.EsSetStringAttrForGraph.restype = c_uint32
esb_lib.EsSetStringAttrForGraph.argtypes = [EsCGraphBuilderPtr, c_char_p, c_char_p]

esb_lib.EsSetBoolAttrForGraph.restype = c_uint32
esb_lib.EsSetBoolAttrForGraph.argtypes = [EsCGraphBuilderPtr, c_char_p, c_bool]

# Tensor属性设置
esb_lib.EsSetInt64AttrForTensor.restype = c_uint32
esb_lib.EsSetInt64AttrForTensor.argtypes = [EsCTensorHolderPtr, c_char_p, c_int64]

esb_lib.EsSetStringAttrForTensor.restype = c_uint32
esb_lib.EsSetStringAttrForTensor.argtypes = [EsCTensorHolderPtr, c_char_p, c_char_p]

esb_lib.EsSetBoolAttrForTensor.restype = c_uint32
esb_lib.EsSetBoolAttrForTensor.argtypes = [EsCTensorHolderPtr, c_char_p, c_bool]

# 节点属性设置
esb_lib.EsSetInt64AttrForNode.restype = c_uint32
esb_lib.EsSetInt64AttrForNode.argtypes = [EsCTensorHolderPtr, c_char_p, c_int64]

esb_lib.EsSetStringAttrForNode.restype = c_uint32
esb_lib.EsSetStringAttrForNode.argtypes = [EsCTensorHolderPtr, c_char_p, c_char_p]

esb_lib.EsSetBoolAttrForNode.restype = c_uint32
esb_lib.EsSetBoolAttrForNode.argtypes = [EsCTensorHolderPtr, c_char_p, c_bool]

# 控制边设置
esb_lib.EsAddControlEdge.restype = c_uint32
esb_lib.EsAddControlEdge.argtypes = [EsCTensorHolderPtr, ctypes.POINTER(EsCTensorHolderPtr), c_int64]


# ============ 操作符函数（仅在生成库可用时定义）============
def _setup_generated_operators():
    """设置生成的操作符函数"""
    if not _generated_lib_available or esb_generated_lib is None:
        return

    # 二元操作符：加减乘除
    esb_generated_lib.EsAdd.restype = EsCTensorHolderPtr
    esb_generated_lib.EsAdd.argtypes = [EsCTensorHolderPtr, EsCTensorHolderPtr]

    esb_generated_lib.EsSub.restype = EsCTensorHolderPtr
    esb_generated_lib.EsSub.argtypes = [EsCTensorHolderPtr, EsCTensorHolderPtr]

    esb_generated_lib.EsMul.restype = EsCTensorHolderPtr
    esb_generated_lib.EsMul.argtypes = [EsCTensorHolderPtr, EsCTensorHolderPtr]

    esb_generated_lib.EsDiv.restype = EsCTensorHolderPtr
    esb_generated_lib.EsDiv.argtypes = [EsCTensorHolderPtr, EsCTensorHolderPtr]


# 尝试设置操作符函数
_setup_generated_operators()


# 导出函数，用于检查生成库是否可用
def is_generated_lib_available():
    """检查生成的操作符库是否可用"""
    return _generated_lib_available


def get_generated_lib():
    """获取生成的操作符库（如果可用）"""
    if not _generated_lib_available:
        raise RuntimeError(f"Generated library {GENERATED_LIB_NAME} is not available")
    return esb_generated_lib

# ============ Tensor C API ============
esb_lib.EsCreateEsCTensor.restype = c_void_p
esb_lib.EsCreateEsCTensor.argtypes = [c_void_p, ctypes.POINTER(c_int64), c_int64, c_int, c_int]

esb_lib.EsCreateEsCTensorFromFile.restype = c_void_p
esb_lib.EsCreateEsCTensorFromFile.argtypes = [c_char_p, ctypes.POINTER(c_int64), c_int64, c_int, c_int]
