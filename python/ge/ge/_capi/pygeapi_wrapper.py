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
# 尝试在当前文件同目录加载 ge_api_wrapper 动态库
_dir = os.path.dirname(os.path.abspath(__file__))
_so_path = os.path.join(_dir, LIB_NAME)
_geapi_lib = ctypes.CDLL(_so_path)
geapi_lib = _geapi_lib

c_char_p = ctypes.c_char_p
c_int = ctypes.c_int

# 初始化阶段
geapi_lib.GeApiWrapper_GEInitialize.argtypes = [ctypes.POINTER(c_char_p), ctypes.POINTER(c_char_p), c_int]
geapi_lib.GeApiWrapper_GEInitialize.restype = c_int

geapi_lib.GeApiWrapper_GEFinalize.argtypes = []
geapi_lib.GeApiWrapper_GEFinalize.restype = c_int



