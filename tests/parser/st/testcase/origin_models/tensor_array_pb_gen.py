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

import tensorflow as tf
import os
from tensorflow.python.framework import graph_util
from tensorflow.python.ops import gen_data_flow_ops
import numpy as np

with tf.compat.v1.Session(graph=tf.Graph()) as sess:
    size = tf.compat.v1.placeholder(dtype="int32", shape=())
    value = tf.compat.v1.placeholder(dtype="float32", shape=(2,2))
    index = tf.compat.v1.placeholder(dtype="int32", shape=())
    flow = tf.compat.v1.placeholder(dtype="float32", shape=())
    handleTensor = gen_data_flow_ops.tensor_array_v3(size= size, dtype = np.float32)
    output = gen_data_flow_ops.tensor_array_write_v3(handle = handleTensor[0], index=index, value=value, flow_in=flow)
    tf.io.write_graph(sess.graph, logdir="./", name="tensor_array.pb", as_text=False)
