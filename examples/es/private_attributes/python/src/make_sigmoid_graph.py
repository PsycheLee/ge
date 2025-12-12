#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd 2025. All rights reserved.

import numpy as np

from ge.es.graph_builder import GraphBuilder, TensorHolder
from ge.graph import Tensor
from ge.graph.types import DataType, Format
from ge.graph import Graph, DumpFormat
from ge.ge_global import GeApi
from ge.session import Session
from ge.es.all import es_Sigmoid, es_Add


def build_sigmoid_add_graph():
    # 1、创建图构建器
    builder = GraphBuilder("MakeSigmoidAddGraph")
    # 2、创建图输入节点
    input_tensor_holder1 = builder.create_input(
        index=0,
        name="input",
        data_type=DataType.DT_FLOAT,
        shape=[2, 3]
    )
    sigmoid0 = es_Sigmoid.Sigmoid(input_tensor_holder1)
    sigmoid0.SetAttrForNode("_stream_label", "label_0");

    sigmoid1 = es_Sigmoid.Sigmoid(input_tensor_holder1)
    sigmoid1.SetAttrForNode("node_rank", 1);
    sigmoid1.SetAttrForNode("execution_priority", 2);
    sigmoid1.SetAttrForNode("memory_optimization", True);
    sigmoid1.SetAttrForNode("_stream_label", "label_1");
    add_tensor_holder = es_Add.Add(sigmoid0, sigmoid1);
    # 3、设置图输出节点
    builder.set_graph_output(add_tensor_holder, 0)
    # 4、构建图
    return builder.build_and_reset()


def dump_sigmoid_add_graph(graph):
    graph.dump_to_file(format=DumpFormat.kOnnx, suffix="make_sigmoid_graph")


graph = build_sigmoid_add_graph()
dump_sigmoid_add_graph(graph)
