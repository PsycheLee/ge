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
import sys

LIB_NAME = "libgraph_wrapper.so"
# 尝试在当前文件同目录加载 session_wrapper 动态库
_dir = os.path.dirname(os.path.abspath(__file__))
_so_path = os.path.join(_dir, LIB_NAME)

_session_lib = ctypes.CDLL(_so_path)
session_lib = _session_lib

# 常用C类型别名
c_void_p = ctypes.c_void_p
# c_char_p 会自动转换为 Python 字符串
c_char_p = ctypes.c_char_p
c_int = ctypes.c_int
c_int32 = ctypes.c_int32
c_uint32 = ctypes.c_uint32

# ============ Session C API ============

session_lib.GeApiWrapper_Session_CreateSession.argtypes = []
session_lib.GeApiWrapper_Session_CreateSession.restype = c_void_p

session_lib.GeApiWrapper_Session_AddGraph.argtypes = [c_void_p, c_uint32, c_void_p]
session_lib.GeApiWrapper_Session_AddGraph.restype = c_int

session_lib.GeApiWrapper_Session_RunGraph.argtypes = [c_void_p, c_uint32, ctypes.POINTER(c_void_p), c_int]
session_lib.GeApiWrapper_Session_RunGraph.restype = c_int

session_lib.GeApiWrapper_Session_DestroySession.argtypes =  [c_void_p]
session_lib.GeApiWrapper_Session_DestroySession.restype = None


