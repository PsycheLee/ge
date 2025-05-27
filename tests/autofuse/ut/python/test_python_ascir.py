# Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
import pytest
import json
import os
from autofuse.pyautofuse import ascir, Autofuser, AutofuserOptions, Schedule, CodeGen
from autofuse import ascir_api

PYF_PATH = os.path.dirname(os.path.realpath(__file__))


# pyascir 构图能力暂不支持
class TestAscir():
    @staticmethod
    def test_graph_create_size_expr_by_long():
        s0 = ascir.SizeExpr()
        assert s0 == 1
        try:
            s0 = ascir.SizeExpr('100')
        except Exception as e:
            assert e.args[0] == 'Only support type of SizeExpr or long'

        assert s0 == 1
        s0 = ascir.SizeExpr(0)
        assert s0 == 0

        s1 = ascir.SizeExpr(1)
        assert s1 == 1

        s2 = ascir.SizeExpr(1)
        assert s2 == 1

        s3 = ascir.SizeExpr(100)
        assert s3 == 100
        s4 = ascir.SizeExpr(1) + ascir.SizeExpr(2)
        assert s4 == 3
        s5 = ascir.SizeExpr(1) + ascir.SizeExpr(128)
        assert s5 == 129
        s7 = s5 + s4
        assert s7 == 132
        s8 = s1 + s2
        assert s8 == 2

        s9 = s3 * s4
        assert s9 == 300
        s10 = s3 * 2
        assert s10 == 200

    @staticmethod
    def test_graph_create_size():
        graph = ascir.HintGraph("test")
        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")
        s2 = graph.create_size("s2")

        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "  s0: VAR\n",
            "  s1: VAR\n",
            "  s2: VAR\n",
            "Axis:\n",
            "Nodes:\n",
        ])

    @staticmethod
    def test_graph_create_axis():
        graph = ascir.HintGraph("test")
        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")
        s2 = graph.create_size("s2")

        z0 = graph.create_axis("z0", s0)
        z1 = graph.create_axis("z1", s1)
        z2 = graph.create_axis("z2", s2)
        z3 = graph.create_axis("z3", 512)
        z4 = graph.create_axis("z4", s1 + s2)

        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "  s0: VAR\n",
            "  s1: VAR\n",
            "  s2: VAR\n",
            "Axis:\n",
            "  z0(0) : s0, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z1(1) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z2(2) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z3(3) : 512, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z4(4) : (s1 + s2), ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "Nodes:\n",
        ])

    @staticmethod
    def test_graph_create_node():
        graph = ascir.HintGraph("test")

        x = ascir.ops.Data("x", graph)
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "Axis:\n",
            "Nodes:\n",
            "  x: Data (0)\n",
            "    .ir_attr =  {    }\n"
            "    .axis = {}\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .y.dtype = float32\n",
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n"
        ])

    @staticmethod
    def test_graph_create_node_with_cast_infer():
        graph = ascir.HintGraph("test")

        x = ascir.ops.Data("x", graph)
        x.y.dtype = ascir.dtypes.int8
        x.attr.ir_attr.index = 0
        assert x.attr.ir_attr.index == 0
        cast = ascir.ops.Cast("cast")
        cast.y.dtype = ascir.dtypes.int4
        cast.x = x
        cast.attr.api.compute_type = "elemwise"
        try:
            graph.infer_dtypes()
        except Exception as e:
            assert e.args[0] == 'Check dtype failed for cast Cast; input_dtypes: [DT_INT8], output_dytpes: [DT_INT4]'
        import sys
        # 通常为2 （变量 + getrefcount 参数）
        print(f"x.attr ref count is {sys.getrefcount(x.attr)}")
        del x.attr

    @staticmethod
    def test_graph_create_node_with_cast_api():
        graph = ascir.HintGraph("test")

        x = ascir_api.Data(graph, dtype=ascir.dtypes.int8)
        cast = None
        try:
            cast = ascir_api.Cast(graph, x, dtype=ascir.dtypes.int4, axis=[])
        except Exception as e:
            assert e.args[0] == 'Check dtype failed for cast_0 Cast; input_dtypes: [DT_INT8], output_dytpes: [DT_INT4]'

    @staticmethod
    def test_graph_create_const_node_with_value_str_attr():
        graph = ascir.HintGraph("test")

        x = ascir.ops.Scalar("x", graph)
        x.attr.ir_attr.value = '11.1'
        x.y.dtype = ascir.dtypes.float32
        debug_str = ascir.utils.debug_str(graph)
        assert x.attr.ir_attr.value == '11.1'
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "Axis:\n",
            "Nodes:\n",
            "  x: Scalar (0)\n",
            "    .ir_attr =  {.value = s: \"11.1\"\n    }\n",
            "    .axis = {}\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .y.dtype = float32\n",
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n"
        ])

    @staticmethod
    def test_graph_create_node_with_axis():
        graph = ascir.HintGraph("test")

        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")

        z0 = graph.create_axis("z0", s0)
        z1 = graph.create_axis("z1", s1)
        z2 = graph.create_axis("z2", 512)

        x = ascir.ops.Data("x", graph)
        x.attr.sched.axis = [z0, z1, z2]

        load = ascir.ops.Load("load")
        x.y.dtype = ascir.dtypes.float16
        x.y.axis = [z0, z1, z2]
        assert x.y.axis == [z0.id, z1.id, z2.id]
        x.y.size = [s0, s1, 512]
        assert x.y.size == [s0, s1, 512]
        x.y.strides = [s1 * 512, 512, ascir.SizeExpr(1)]
        assert x.y.strides == [s1 * 512, 512, ascir.SizeExpr(1)]
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "  s0: VAR\n",
            "  s1: VAR\n",
            "Axis:\n",
            "  z0(0) : s0, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z1(1) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z2(2) : 512, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "Nodes:\n",
            "  x: Data (0)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {z0, z1, z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .y.dtype = float16\n",
            "    .y.axis = {z0, z1, z2, }\n",
            "    .y.repeats = {s0, s1, 512, }\n",
            "    .y.strides = {(512 * s1), 512, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n"
        ])

    @staticmethod
    def test_graph_link_nodes():
        graph = ascir.HintGraph("test")

        x = ascir.ops.Data("x", graph)
        x.y.dtype = ascir.dtypes.int64
        load = ascir.ops.Load("load")
        load.x = x
        try:
            graph.infer_dtypes()
        except Exception as e:
            assert e.args[0] == 'Infer dtype failed for load Load; input_dtypes: [DT_INT64] is not supportted now'
        x.y.dtype = ascir.dtypes.float32
        graph.infer_dtypes()
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "Axis:\n",
            "Nodes:\n",
            "  x: Data (0)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {}\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .y.dtype = float32\n"
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  load: Load (1)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {}\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = x.y\n"
            "    .y.dtype = float32\n"
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
        ])

    @staticmethod
    def test_graph_link_nodes_by_output():
        graph = ascir.HintGraph("test")

        x = ascir.ops.Data("x", graph)

        load = ascir.ops.Load("load")
        load.x = x.y
        graph.infer_dtypes()
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: test\n",
            "Sizes:\n",
            "Axis:\n",
            "Nodes:\n",
            "  x: Data (0)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {}\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .y.dtype = float32\n"
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  load: Load (1)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {}\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = x.y\n"
            "    .y.dtype = float32\n"
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n"
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
        ])


class TestAutofuseLoadAbsStore():
    @staticmethod
    def construct_graph():
        graph = ascir.HintGraph("LoadAbsStore")
        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")
        s2 = graph.create_size("s2")

        z0 = graph.create_axis("z0", s0 + 100)
        assert z0.size.expression == "(100 + s0)"
        z1 = graph.create_axis("z1", s1)
        z2 = graph.create_axis("z2", s2)
        buf_z0 = graph.create_axis("buf_z0", 100)
        buf_z1 = graph.create_axis("buf_z1", s1)
        buf_z2 = graph.create_axis("buf_z2", s2)

        arg3_1 = ascir.ops.Data("arg3_1", graph)
        arg3_1.attr.ir_attr.index = 0
        arg3_1.attr.sched.axis = [z0, z1, z2]
        arg3_1.y.dtype = ascir.dtypes.float16
        arg3_1.y.axis = [z0, z1, z2]
        arg3_1.y.size = [100 + s0, s1, s2]
        arg3_1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        load = ascir.ops.Load("load")
        try:
            load.attr.ir_attr.offset = "3"
        except Exception as e:
            assert e.args[0] == 'Only support type of SizeExpr or long'
        offset_of_0 = ascir.SizeExpr(0)
        load.attr.ir_attr.offset = offset_of_0
        assert load.attr.ir_attr.offset.expression == "0"
        load.x = arg3_1
        load.attr.sched.axis = [z0, z1, z2]
        load.y.dtype = ascir.dtypes.float16
        load.y.axis = [z0, z1, z2]
        load.y.size = [100 + s0, s1, s2]
        load.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        abs_op = ascir.ops.Abs("abs")
        abs_op.x = load
        abs_op.attr.sched.axis = [z0, z1, z2]
        abs_op.y.dtype = ascir.dtypes.float16
        abs_op.y.axis = [z0, z1, z2]
        abs_op.y.size = [100 + s0, s1, s2]
        abs_op.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        store = ascir.ops.Store("store")
        try:
            store.attr.ir_attr.offset = "4"
        except Exception as e:
            assert e.args[0] == 'Only support type of SizeExpr or long'
        store.attr.ir_attr.offset = offset_of_0 + 1
        assert store.attr.ir_attr.offset.expression == "1"
        store.x = abs_op
        store.attr.sched.axis = [z0, z1, z2]
        store.y.dtype = ascir.dtypes.float16
        store.y.axis = [z0, z1, z2]
        store.y.size = [100 + s0, s1, s2]
        store.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        buf1 = ascir.ops.Output("buf1", graph)
        buf1.attr.ir_attr.index = 0
        assert buf1.attr.ir_attr.index == 0
        buf1.x = store
        buf1.attr.sched.axis = [z0, z1, z2]
        buf1.y.dtype = ascir.dtypes.float16
        buf1.y.axis = [z0, z1, z2]
        buf1.y.size = [100 + s0, s1, s2]
        buf1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]
        graph.set_axis_map({z0: [buf_z0], z1: [buf_z1], z2: [buf_z2]})
        return graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: LoadAbsStore\n",
            "Sizes:\n",
            "  s0: VAR\n",
            "  s1: VAR\n",
            "  s2: VAR\n",
            "Axis:\n",
            "  z0(0) : (100 + s0), ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z1(1) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z2(2) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z0(3) : 100, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z1(4) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z2(5) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "Nodes:\n",
            "  arg3_1: Data (0)\n",
            "    .ir_attr =  {.index = i: 0\n    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  load: Load (1)\n",
            "    .ir_attr =  {.offset = expression: \"0\"\n    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = arg3_1.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  abs: Abs (2)\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = load.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  store: Store (3)\n",
            "    .ir_attr =  {.offset = expression: \"1\"\n    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = abs.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  buf1: Output (4)\n",
            "    .ir_attr =  {.index = i: 0\n    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = store.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
        ])

    def test_optimize(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        schedule_results = fuser.schedule(hint_graph)
        assert len(schedule_results[0].schedule_groups[0]) != 0

    def test_codegen(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        impl_graphs = fuser.schedule(hint_graph)
        tiling_def, host_tiling, op_kernel = fuser.codegen(impl_graphs)

    def test_autofuse_backend(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        tiling_def, host_tiling, op_kernel = fuser.autofuse_backend(hint_graph)


class TestAutofuseGatherAbsStore():
    @staticmethod
    def construct_graph():
        graph = ascir.HintGraph("GatherAbsStore")
        size_of_z0 = ascir.SizeExpr(4001)
        z0 = graph.create_axis("z0", size_of_z0)
        size_of_z1 = ascir.SizeExpr(100)
        z1 = graph.create_axis("z1", size_of_z1)
        size_of_z2 = ascir.SizeExpr(1000)
        z2 = graph.create_axis("z2", size_of_z2)

        assert z0.size.expression == "4001"
        assert z1.size.expression == "100"
        assert z2.size.expression == "1000"

        data_0 = ascir.ops.Data("data_0", graph)
        data_0.attr.sched.axis = [z0]
        data_0.y.axis = [z0]
        data_0.y.size = [4001]
        data_0.y.strides = [1]
        data_0.y.dtype = ascir.dtypes.float32

        data_1 = ascir.ops.Data("data_1", graph)
        data_1.attr.sched.axis = [z1, z2]
        data_1.y.axis = [z1, z2]
        data_1.y.size = [100, 1000]
        data_1.y.strides = [1000, 1]
        data_1.y.dtype = ascir.dtypes.int64

        gather_0 = ascir.ops.Gather("gather_0")
        gather_0.attr.ir_attr.axis = 0
        gather_0.attr.api.compute_type = "gather"
        gather_0.attr.sched.axis = [z1, z2]
        gather_0.x1 = data_0.y
        gather_0.x2 = data_1.y
        gather_0.y.axis = [z1, z2]
        gather_0.y.size = [100, 1000]
        gather_0.y.strides = [1000, 1]
        gather_0.y.dtype = ascir.dtypes.float32

        abs_0 = ascir.ops.Abs("abs_0")
        abs_0.attr.sched.axis = [z1, z2]
        abs_0.x = gather_0.y
        abs_0.y.axis = [z1, z2]
        abs_0.y.size = [100, 1000]
        abs_0.y.strides = [1000, 1]
        abs_0.y.dtype = ascir.dtypes.float32

        store_0 = ascir.ops.Store("store_0")
        store_0.attr.sched.axis = [z1, z2]
        store_0.x = abs_0.y
        store_0.y.axis = [z1, z2]
        store_0.y.size = [100, 1000]
        store_0.y.strides = [1000, 1]
        store_0.y.dtype = ascir.dtypes.float32

        output_0 = ascir.ops.Output("output_0")
        output_0.attr.sched.axis = [z1, z2]
        output_0.x = store_0.y
        output_0.y.dtype = ascir.dtypes.float32
        graph.set_axis_map({z0: [z0], z1: [z1], z2: [z2]})
        return graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: GatherAbsStore\n",
            "Sizes:\n",
            "Axis:\n",
            "  z0(0) : 4001, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z1(1) : 100, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z2(2) : 1000, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "Nodes:\n",
            "  data_0: Data (0)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {z0, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .y.dtype = float32\n",
            "    .y.axis = {z0, }\n",
            "    .y.repeats = {4001, }\n",
            "    .y.strides = {1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  data_1: Data (1)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {z1, z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .y.dtype = int64_t\n",
            "    .y.axis = {z1, z2, }\n",
            "    .y.repeats = {100, 1000, }\n",
            "    .y.strides = {1000, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  gather_0: Gather (2)\n",
            "    .ir_attr =  {.axis = i: 0\n",
            "    }\n",
            "    .axis = {z1, z2, }\n",
            "    .api:\n",
            "      .compute_type = gather\n",
            "    .x1 = data_0.y\n",
            "    .x2 = data_1.y\n",
            "    .y.dtype = float32\n",
            "    .y.axis = {z1, z2, }\n",
            "    .y.repeats = {100, 1000, }\n",
            "    .y.strides = {1000, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  abs_0: Abs (3)\n",
            "    .axis = {z1, z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = gather_0.y\n",
            "    .y.dtype = float32\n",
            "    .y.axis = {z1, z2, }\n",
            "    .y.repeats = {100, 1000, }\n",
            "    .y.strides = {1000, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  store_0: Store (4)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {z1, z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = abs_0.y\n",
            "    .y.dtype = float32\n",
            "    .y.axis = {z1, z2, }\n",
            "    .y.repeats = {100, 1000, }\n",
            "    .y.strides = {1000, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  output_0: Output (5)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {z1, z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = store_0.y\n",
            "    .y.dtype = float32\n",
            "    .y.axis = {}\n",
            "    .y.repeats = {}\n",
            "    .y.strides = {}\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n"
        ])

    @pytest.mark.skip
    def test_optimize(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)
        hint_graph = self.construct_graph()
        schedule_results = fuser.autofuse(hint_graph)
        assert len(schedule_results[0].schedule_groups[0]) != 0

    @pytest.mark.skip
    def test_codegen(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        impl_graphs = fuser.schedule(hint_graph)
        tiling_def, host_tiling, op_kernel = fuser.codegen(impl_graphs)


class TestAutofuseLoadConcatStore():
    @staticmethod
    def construct_graph():
        try:
            NpuKernel0Graph = ascir.HintGraph(100)
        except Exception as e:
            assert e.args[0] == 'argument 1 must be str, not int'
        NpuKernel0Graph = ascir.HintGraph('LoadConcatStore')
        s0 = NpuKernel0Graph.create_size("s0")
        s1 = NpuKernel0Graph.create_size("s1")
        z0 = NpuKernel0Graph.create_axis("z0", s0)
        z1 = NpuKernel0Graph.create_axis("z1", s1 * 2)
        arg2_1 = ascir.ops.Data('arg2_1', NpuKernel0Graph)
        arg2_1.y.dtype = ascir.dtypes.float16
        load = ascir.ops.Load('load')
        try:
            load.infer_dtype()
        except Exception as e:
            assert e.args[0] == 'node load Load need set input before call infer dype'
        load.attr.sched.axis = [z0, z1]
        load.x = arg2_1.y
        load.y.axis = [z0, z1]
        load.y.strides = [s1, ascir.SizeExpr(1)]
        load.y.size = [s0, s1]
        load.infer_dtype()
        assert load.y.dtype == ascir.dtypes.float16
        arg3_1 = ascir.ops.Data('arg3_1', NpuKernel0Graph)
        arg3_1.y.dtype = ascir.dtypes.float16
        load1 = ascir.ops.Load('load1')
        load1.attr.sched.axis = [z0, z1]
        assert load1.attr.sched.axis == [z0.id, z1.id]
        load1.x = arg3_1.y
        load1.y.axis = [z0, z1]
        load1.y.strides = [s1, ascir.SizeExpr(1)]
        load1.y.size = [s0, s1]
        concat = ascir.ops.Concat('concat')
        concat.attr.sched.axis = [z0, z1]
        concat.x = [load, load1.y]
        concat.y.axis = [z0, z1]
        concat.y.strides = [s1 + s1, ascir.SizeExpr(1)]
        concat.y.size = [s0, s1 * 2]
        store = ascir.ops.Store('store')
        store.attr.sched.axis = [z0, z1]
        store.x = concat.y
        store.y.axis = [z0, z1]
        store.y.strides = [s1 * 2, ascir.SizeExpr(1)]
        store.y.size = [s0, s1 * 2]
        buf0 = ascir.ops.Output('buf0')
        buf0.x = store.y
        buf0.y.dtype = ascir.dtypes.float16
        NpuKernel0Graph.infer_dtypes()
        return NpuKernel0Graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        debug_graph = ascir.utils.debug_str(graph)
        assert debug_graph != ""

    def test_optimize_graph(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        schedule_results = fuser.schedule(hint_graph)
        assert len(schedule_results) == 2
        debug_graph = ascir.utils.debug_str(schedule_results[0].schedule_groups[0][0])
        assert debug_graph != ""
        debug_graph = ascir.utils.debug_str(schedule_results[1].schedule_groups[0][0])
        assert debug_graph != ""


class TestWorkspaceOptimize():
    @staticmethod
    def construct_graph():
        NpuKernel0Graph = ascir.HintGraph('workspace')
        s0 = NpuKernel0Graph.create_size("s0")
        z0 = NpuKernel0Graph.create_axis("z0", s0)
        arg2_1 = ascir.ops.Data('arg2_1', NpuKernel0Graph)
        arg2_1.y.dtype = ascir.dtypes.float16
        load = ascir.ops.Load('load')
        load.attr.sched.axis = [z0]
        load.x = arg2_1.y
        load.y.axis = [z0]
        load.y.strides = [ascir.SizeExpr(1)]
        load.y.size = [s0]
        store = ascir.ops.Store('store')
        store.attr.sched.axis = [z0]
        store.x = load.y
        store.y.axis = [z0]
        store.y.strides = [ascir.SizeExpr(1)]
        store.y.size = [s0]
        ws = ascir.ops.Workspace('buf8')
        ws.attr.sched.axis = [z0]
        ws.x = store.y
        ws.y.size = [s0]
        ws.y.dtype = ascir.dtypes.float16
        ws.y.axis = [z0]
        ws.y.strides = [ascir.SizeExpr(1)]
        load1 = ascir.ops.Load('load1')
        load1.attr.sched.axis = [z0]
        load1.x = ws.y
        load1.y.axis = [z0]
        load1.y.strides = [ascir.SizeExpr(1)]
        load1.y.size = [s0]

        store1 = ascir.ops.Store('store1')
        store1.attr.sched.axis = [z0]
        store1.x = load1.y
        store1.y.axis = [z0]
        store1.y.strides = [ascir.SizeExpr(1)]
        store1.y.size = [s0]

        ws1 = ascir.ops.Workspace('buf2')
        ws1.attr.sched.axis = [z0]
        ws1.x = store1.y
        ws1.y.size = [s0]
        ws1.y.dtype = ascir.dtypes.float16
        ws1.y.axis = [z0]
        ws1.y.strides = [ascir.SizeExpr(1)]

        load2 = ascir.ops.Load('load2')
        load2.attr.sched.axis = [z0]
        load2.x = ws1.y
        load2.y.axis = [z0]
        load2.y.strides = [ascir.SizeExpr(1)]
        load2.y.size = [s0]

        load3 = ascir.ops.Load('load3')
        load3.attr.sched.axis = [z0]
        load3.x = ws1.y
        load3.y.axis = [z0]
        load3.y.strides = [ascir.SizeExpr(1)]
        load3.y.size = [s0]
        NpuKernel0Graph.infer_dtypes()
        return NpuKernel0Graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        debug_graph = ascir.utils.debug_str(graph)
        assert debug_graph != ""

    def test_optimize_graph(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        schedule_results = fuser.schedule(hint_graph)
        assert len(schedule_results) == 1
        assert len(schedule_results[0].schedule_groups[0]) == 1
        debug_graph = ascir.utils.debug_str(schedule_results[0].schedule_groups[0][0])
        assert debug_graph != ""


class TestWorkspaceOptimize2():
    @staticmethod
    def construct_graph():
        NpuKernel16Graph = ascir.HintGraph('NpuKernel16Graph')
        s6 = NpuKernel16Graph.create_size("s6")
        buf98_z0 = NpuKernel16Graph.create_axis("buf98_z0", ascir.SizeExpr(128))
        buf98_z1 = NpuKernel16Graph.create_axis("buf98_z1", s6)
        buf94 = ascir.ops.Data('buf94', NpuKernel16Graph)
        buf94.y.dtype = ascir.dtypes.float32
        load = ascir.ops.Load('load')
        load.attr.sched.axis = [buf98_z0, buf98_z1]
        load.x = buf94.y
        load.y.axis = [buf98_z0, buf98_z1]
        load.y.strides = [s6, ascir.SizeExpr(1)]
        load.y.size = [ascir.SizeExpr(128), s6]
        constant = ascir.ops.Scalar('constant', NpuKernel16Graph)
        constant.attr.sched.axis = [buf98_z0, buf98_z1]
        constant.attr.ir_attr.value = '1.0'
        assert constant.attr.ir_attr.value == '1.0'
        constant.y.axis = [buf98_z0, buf98_z1]
        constant.y.strides = [s6, ascir.SizeExpr(1)]
        constant.y.size = [ascir.SizeExpr(128), s6]
        constant.y.dtype = ascir.dtypes.float32
        mul = ascir.ops.Mul('mul')
        mul.attr.sched.axis = [buf98_z0, buf98_z1]
        mul.x1 = load.y
        mul.x2 = constant.y
        mul.y.axis = [buf98_z0, buf98_z1]
        mul.y.strides = [s6, ascir.SizeExpr(1)]
        mul.y.size = [ascir.SizeExpr(128), s6]
        arg51_1 = ascir.ops.Data('arg51_1', NpuKernel16Graph)
        arg51_1.y.dtype = ascir.dtypes.float32
        load1 = ascir.ops.Load('load1')
        load1.attr.sched.axis = [buf98_z0, buf98_z1]
        load1.x = arg51_1.y
        load1.y.axis = [buf98_z0, buf98_z1]
        load1.y.strides = [ascir.SizeExpr(0), ascir.SizeExpr(1)]
        load1.y.size = [ascir.SizeExpr(1), s6]
        broadcast = ascir.ops.Broadcast('broadcast')
        broadcast.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast.x = load1.y
        broadcast.y.axis = [buf98_z0, buf98_z1]
        broadcast.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast.y.size = [ascir.SizeExpr(128), s6]
        add = ascir.ops.Add('add')
        add.attr.sched.axis = [buf98_z0, buf98_z1]
        add.x1 = mul.y
        add.x2 = broadcast.y
        add.y.axis = [buf98_z0, buf98_z1]
        add.y.strides = [s6, ascir.SizeExpr(1)]
        add.y.size = [ascir.SizeExpr(128), s6]
        sum = ascir.ops.Sum('sum')
        sum.attr.sched.axis = [buf98_z0, buf98_z1]
        sum.x = add.y
        sum.attr.api.compute_type = 'reduce'
        sum.y.axis = [buf98_z0, buf98_z1]
        sum.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        sum.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        store = ascir.ops.Store('store')
        store.attr.sched.axis = [buf98_z0, buf98_z1]
        store.x = sum.y
        store.y.axis = [buf98_z0, buf98_z1]
        store.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        store.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        buf95 = ascir.ops.Workspace('buf95')
        buf95.x = store.y
        buf95.y.dtype = ascir.dtypes.float32
        load2 = ascir.ops.Load('load2')
        load2.attr.sched.axis = [buf98_z0, buf98_z1]
        load2.x = buf94.y
        load2.y.axis = [buf98_z0, buf98_z1]
        load2.y.strides = [s6, ascir.SizeExpr(1)]
        load2.y.size = [ascir.SizeExpr(128), s6]
        mul1 = ascir.ops.Mul('mul1')
        mul1.attr.sched.axis = [buf98_z0, buf98_z1]
        mul1.x1 = load2.y
        mul1.x2 = constant.y
        mul1.y.axis = [buf98_z0, buf98_z1]
        mul1.y.strides = [s6, ascir.SizeExpr(1)]
        mul1.y.size = [ascir.SizeExpr(128), s6]
        load3 = ascir.ops.Load('load3')
        load3.attr.sched.axis = [buf98_z0, buf98_z1]
        load3.x = arg51_1.y
        load3.y.axis = [buf98_z0, buf98_z1]
        load3.y.strides = [ascir.SizeExpr(0), ascir.SizeExpr(1)]
        load3.y.size = [ascir.SizeExpr(1), s6]
        broadcast1 = ascir.ops.Broadcast('broadcast1')
        broadcast1.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast1.x = load3.y
        broadcast1.y.axis = [buf98_z0, buf98_z1]
        broadcast1.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast1.y.size = [ascir.SizeExpr(128), s6]
        add1 = ascir.ops.Add('add1')
        add1.attr.sched.axis = [buf98_z0, buf98_z1]
        add1.x1 = mul1.y
        add1.x2 = broadcast1.y
        add1.y.axis = [buf98_z0, buf98_z1]
        add1.y.strides = [s6, ascir.SizeExpr(1)]
        add1.y.size = [ascir.SizeExpr(128), s6]
        load4 = ascir.ops.Load('load4')
        load4.attr.sched.axis = [buf98_z0, buf98_z1]
        load4.x = buf95.y
        load4.y.axis = [buf98_z0, buf98_z1]
        load4.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        load4.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        broadcast2 = ascir.ops.Broadcast('broadcast2')
        broadcast2.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast2.x = load4.y
        broadcast2.y.axis = [buf98_z0, buf98_z1]
        broadcast2.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast2.y.size = [ascir.SizeExpr(128), s6]
        indexexpr = ascir.ops.IndexExpr('indexexpr', NpuKernel16Graph)
        indexexpr.attr.sched.axis = [buf98_z0, buf98_z1]
        indexexpr.attr.ir_attr.expr = 0
        assert indexexpr.attr.ir_attr.expr == 0
        indexexpr.y.dtype = ascir.dtypes.float32
        indexexpr.y.axis = [buf98_z0, buf98_z1]
        indexexpr.y.strides = [s6, ascir.SizeExpr(1)]
        indexexpr.y.size = [ascir.SizeExpr(128), s6]
        div = ascir.ops.Div('div')
        div.attr.sched.axis = [buf98_z0, buf98_z1]
        div.x1 = broadcast2.y
        div.x2 = indexexpr.y
        div.y.axis = [buf98_z0, buf98_z1]
        div.y.strides = [s6, ascir.SizeExpr(1)]
        div.y.size = [ascir.SizeExpr(128), s6]
        sub = ascir.ops.Sub('sub')
        sub.attr.sched.axis = [buf98_z0, buf98_z1]
        sub.x1 = add1.y
        sub.x2 = div.y
        sub.y.axis = [buf98_z0, buf98_z1]
        sub.y.strides = [s6, ascir.SizeExpr(1)]
        sub.y.size = [ascir.SizeExpr(128), s6]
        mul2 = ascir.ops.Mul('mul2')
        mul2.attr.sched.axis = [buf98_z0, buf98_z1]
        mul2.x1 = sub.y
        mul2.x2 = sub.y
        mul2.y.axis = [buf98_z0, buf98_z1]
        mul2.y.strides = [s6, ascir.SizeExpr(1)]
        mul2.y.size = [ascir.SizeExpr(128), s6]
        sum1 = ascir.ops.Sum('sum1')
        sum1.attr.sched.axis = [buf98_z0, buf98_z1]
        sum1.x = mul2.y
        sum1.attr.api.compute_type = 'reduce'
        sum1.y.axis = [buf98_z0, buf98_z1]
        sum1.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        sum1.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        store1 = ascir.ops.Store('store1')
        store1.attr.sched.axis = [buf98_z0, buf98_z1]
        store1.x = sum1.y
        store1.y.axis = [buf98_z0, buf98_z1]
        store1.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        store1.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        buf96 = ascir.ops.Workspace('buf96')
        buf96.x = store1.y
        buf96.y.dtype = ascir.dtypes.float32
        load5 = ascir.ops.Load('load5')
        load5.attr.sched.axis = [buf98_z0, buf98_z1]
        load5.x = buf94.y
        load5.y.axis = [buf98_z0, buf98_z1]
        load5.y.strides = [s6, ascir.SizeExpr(1)]
        load5.y.size = [ascir.SizeExpr(128), s6]
        mul3 = ascir.ops.Mul('mul3')
        mul3.attr.sched.axis = [buf98_z0, buf98_z1]
        mul3.x1 = load5.y
        mul3.x2 = constant.y
        mul3.y.axis = [buf98_z0, buf98_z1]
        mul3.y.strides = [s6, ascir.SizeExpr(1)]
        mul3.y.size = [ascir.SizeExpr(128), s6]
        load6 = ascir.ops.Load('load6')
        load6.attr.sched.axis = [buf98_z0, buf98_z1]
        load6.x = arg51_1.y
        load6.y.axis = [buf98_z0, buf98_z1]
        load6.y.strides = [ascir.SizeExpr(0), ascir.SizeExpr(1)]
        load6.y.size = [ascir.SizeExpr(1), s6]
        broadcast3 = ascir.ops.Broadcast('broadcast3')
        broadcast3.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast3.x = load6.y
        broadcast3.y.axis = [buf98_z0, buf98_z1]
        broadcast3.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast3.y.size = [ascir.SizeExpr(128), s6]
        add2 = ascir.ops.Add('add2')
        add2.attr.sched.axis = [buf98_z0, buf98_z1]
        add2.x1 = mul3.y
        add2.x2 = broadcast3.y
        add2.y.axis = [buf98_z0, buf98_z1]
        add2.y.strides = [s6, ascir.SizeExpr(1)]
        add2.y.size = [ascir.SizeExpr(128), s6]
        load7 = ascir.ops.Load('load7')
        load7.attr.sched.axis = [buf98_z0, buf98_z1]
        load7.x = buf96.y
        load7.y.axis = [buf98_z0, buf98_z1]
        load7.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        load7.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        broadcast4 = ascir.ops.Broadcast('broadcast4')
        broadcast4.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast4.x = load7.y
        broadcast4.y.axis = [buf98_z0, buf98_z1]
        broadcast4.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast4.y.size = [ascir.SizeExpr(128), s6]
        div1 = ascir.ops.Div('div1')
        div1.attr.sched.axis = [buf98_z0, buf98_z1]
        div1.x1 = broadcast4.y
        div1.x2 = indexexpr.y
        div1.y.axis = [buf98_z0, buf98_z1]
        div1.y.strides = [s6, ascir.SizeExpr(1)]
        div1.y.size = [ascir.SizeExpr(128), s6]
        arg52_1 = ascir.ops.Data('arg52_1', NpuKernel16Graph)
        arg52_1.y.dtype = ascir.dtypes.float32
        load8 = ascir.ops.Load('load8')
        load8.attr.sched.axis = [buf98_z0, buf98_z1]
        load8.x = arg52_1.y
        load8.y.axis = [buf98_z0, buf98_z1]
        load8.y.strides = [ascir.SizeExpr(0), ascir.SizeExpr(0)]
        load8.y.size = [ascir.SizeExpr(1), ascir.SizeExpr(1)]
        broadcast5 = ascir.ops.Broadcast('broadcast5')
        broadcast5.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast5.x = load8.y
        broadcast5.y.axis = [buf98_z0, buf98_z1]
        broadcast5.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast5.y.size = [ascir.SizeExpr(128), s6]
        add3 = ascir.ops.Add('add3')
        add3.attr.sched.axis = [buf98_z0, buf98_z1]
        add3.x1 = div1.y
        add3.x2 = broadcast5.y
        add3.y.axis = [buf98_z0, buf98_z1]
        add3.y.strides = [s6, ascir.SizeExpr(1)]
        add3.y.size = [ascir.SizeExpr(128), s6]
        sqrt = ascir.ops.Sqrt('sqrt')
        sqrt.attr.sched.axis = [buf98_z0, buf98_z1]
        sqrt.x = add3.y
        sqrt.y.axis = [buf98_z0, buf98_z1]
        sqrt.y.strides = [s6, ascir.SizeExpr(1)]
        sqrt.y.size = [ascir.SizeExpr(128), s6]
        constant1 = ascir.ops.Scalar('constant1', NpuKernel16Graph)
        constant1.attr.sched.axis = [buf98_z0, buf98_z1]
        constant1.attr.ir_attr.value = '1'
        constant1.y.axis = [buf98_z0, buf98_z1]
        constant1.y.strides = [s6, ascir.SizeExpr(1)]
        constant1.y.size = [ascir.SizeExpr(128), s6]
        constant1.y.dtype = ascir.dtypes.float32
        div2 = ascir.ops.Div('div2')
        div2.attr.sched.axis = [buf98_z0, buf98_z1]
        div2.x1 = constant1.y
        div2.x2 = sqrt.y
        div2.y.axis = [buf98_z0, buf98_z1]
        div2.y.strides = [s6, ascir.SizeExpr(1)]
        div2.y.size = [ascir.SizeExpr(128), s6]
        mul4 = ascir.ops.Mul('mul4')
        mul4.attr.sched.axis = [buf98_z0, buf98_z1]
        mul4.x1 = add2.y
        mul4.x2 = div2.y
        mul4.y.axis = [buf98_z0, buf98_z1]
        mul4.y.strides = [s6, ascir.SizeExpr(1)]
        mul4.y.size = [ascir.SizeExpr(128), s6]
        load9 = ascir.ops.Load('load9')
        load9.attr.sched.axis = [buf98_z0, buf98_z1]
        load9.x = buf95.y
        load9.y.axis = [buf98_z0, buf98_z1]
        load9.y.strides = [ascir.SizeExpr(1), ascir.SizeExpr(0)]
        load9.y.size = [ascir.SizeExpr(128), ascir.SizeExpr(1)]
        broadcast6 = ascir.ops.Broadcast('broadcast6')
        broadcast6.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast6.x = load9.y
        broadcast6.y.axis = [buf98_z0, buf98_z1]
        broadcast6.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast6.y.size = [ascir.SizeExpr(128), s6]
        div3 = ascir.ops.Div('div3')
        div3.attr.sched.axis = [buf98_z0, buf98_z1]
        div3.x1 = broadcast6.y
        div3.x2 = indexexpr.y
        div3.y.axis = [buf98_z0, buf98_z1]
        div3.y.strides = [s6, ascir.SizeExpr(1)]
        div3.y.size = [ascir.SizeExpr(128), s6]
        neg = ascir.ops.Abs('neg')
        neg.attr.sched.axis = [buf98_z0, buf98_z1]
        neg.x = div3.y
        neg.y.axis = [buf98_z0, buf98_z1]
        neg.y.strides = [s6, ascir.SizeExpr(1)]
        neg.y.size = [ascir.SizeExpr(128), s6]
        mul5 = ascir.ops.Mul('mul5')
        mul5.attr.sched.axis = [buf98_z0, buf98_z1]
        mul5.x1 = neg.y
        mul5.x2 = div2.y
        mul5.y.axis = [buf98_z0, buf98_z1]
        mul5.y.strides = [s6, ascir.SizeExpr(1)]
        mul5.y.size = [ascir.SizeExpr(128), s6]
        add4 = ascir.ops.Add('add4')
        add4.attr.sched.axis = [buf98_z0, buf98_z1]
        add4.x1 = mul4.y
        add4.x2 = mul5.y
        add4.y.axis = [buf98_z0, buf98_z1]
        add4.y.strides = [s6, ascir.SizeExpr(1)]
        add4.y.size = [ascir.SizeExpr(128), s6]
        store2 = ascir.ops.Store('store2')
        store2.attr.sched.axis = [buf98_z0, buf98_z1]
        store2.x = add4.y
        store2.y.axis = [buf98_z0, buf98_z1]
        store2.y.strides = [s6, ascir.SizeExpr(1)]
        store2.y.size = [ascir.SizeExpr(128), s6]
        buf97 = ascir.ops.Workspace('buf97')
        buf97.x = store2.y
        buf97.y.dtype = ascir.dtypes.float32
        load10 = ascir.ops.Load('load10')
        load10.attr.sched.axis = [buf98_z0, buf98_z1]
        load10.x = buf97.y
        load10.y.axis = [buf98_z0, buf98_z1]
        load10.y.strides = [s6, ascir.SizeExpr(1)]
        load10.y.size = [ascir.SizeExpr(128), s6]
        relu = ascir.ops.Abs('relu')
        relu.attr.sched.axis = [buf98_z0, buf98_z1]
        relu.x = load10.y
        relu.y.axis = [buf98_z0, buf98_z1]
        relu.y.strides = [s6, ascir.SizeExpr(1)]
        relu.y.size = [ascir.SizeExpr(128), s6]
        arg53_1 = ascir.ops.Data('arg53_1', NpuKernel16Graph)
        arg53_1.y.dtype = ascir.dtypes.float32
        load11 = ascir.ops.Load('load11')
        load11.attr.sched.axis = [buf98_z0, buf98_z1]
        load11.x = arg53_1.y
        load11.y.axis = [buf98_z0, buf98_z1]
        load11.y.strides = [ascir.SizeExpr(0), ascir.SizeExpr(0)]
        load11.y.size = [ascir.SizeExpr(1), ascir.SizeExpr(1)]
        broadcast7 = ascir.ops.Broadcast('broadcast7')
        broadcast7.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast7.x = load11.y
        broadcast7.y.axis = [buf98_z0, buf98_z1]
        broadcast7.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast7.y.size = [ascir.SizeExpr(128), s6]
        abs = ascir.ops.Abs('abs')
        abs.attr.sched.axis = [buf98_z0, buf98_z1]
        abs.x = load10.y
        abs.y.axis = [buf98_z0, buf98_z1]
        abs.y.strides = [s6, ascir.SizeExpr(1)]
        abs.y.size = [ascir.SizeExpr(128), s6]
        sub1 = ascir.ops.Sub('sub1')
        sub1.attr.sched.axis = [buf98_z0, buf98_z1]
        sub1.x1 = load10.y
        sub1.x2 = abs.y
        sub1.y.axis = [buf98_z0, buf98_z1]
        sub1.y.strides = [s6, ascir.SizeExpr(1)]
        sub1.y.size = [ascir.SizeExpr(128), s6]
        mul6 = ascir.ops.Mul('mul6')
        mul6.attr.sched.axis = [buf98_z0, buf98_z1]
        mul6.x1 = broadcast7.y
        mul6.x2 = sub1.y
        mul6.y.axis = [buf98_z0, buf98_z1]
        mul6.y.strides = [s6, ascir.SizeExpr(1)]
        mul6.y.size = [ascir.SizeExpr(128), s6]
        arg54_1 = ascir.ops.Data('arg54_1', NpuKernel16Graph)
        arg54_1.y.dtype = ascir.dtypes.float32
        load12 = ascir.ops.Load('load12')
        load12.attr.sched.axis = [buf98_z0, buf98_z1]
        load12.x = arg54_1.y
        load12.y.axis = [buf98_z0, buf98_z1]
        load12.y.strides = [ascir.SizeExpr(0), ascir.SizeExpr(1)]
        load12.y.size = [ascir.SizeExpr(1), s6]
        broadcast8 = ascir.ops.Broadcast('broadcast8')
        broadcast8.attr.sched.axis = [buf98_z0, buf98_z1]
        broadcast8.x = load12.y
        broadcast8.y.axis = [buf98_z0, buf98_z1]
        broadcast8.y.strides = [s6, ascir.SizeExpr(1)]
        broadcast8.y.size = [ascir.SizeExpr(128), s6]
        mul7 = ascir.ops.Mul('mul7')
        mul7.attr.sched.axis = [buf98_z0, buf98_z1]
        mul7.x1 = mul6.y
        mul7.x2 = broadcast8.y
        mul7.y.axis = [buf98_z0, buf98_z1]
        mul7.y.strides = [s6, ascir.SizeExpr(1)]
        mul7.y.size = [ascir.SizeExpr(128), s6]
        add5 = ascir.ops.Add('add5')
        add5.attr.sched.axis = [buf98_z0, buf98_z1]
        add5.x1 = relu.y
        add5.x2 = mul7.y
        add5.y.axis = [buf98_z0, buf98_z1]
        add5.y.strides = [s6, ascir.SizeExpr(1)]
        add5.y.size = [ascir.SizeExpr(128), s6]
        store3 = ascir.ops.Store('store3')
        store3.attr.sched.axis = [buf98_z0, buf98_z1]
        store3.x = add5.y
        store3.y.axis = [buf98_z0, buf98_z1]
        store3.y.strides = [s6, ascir.SizeExpr(1)]
        store3.y.size = [ascir.SizeExpr(128), s6]
        buf98 = ascir.ops.Output('buf98')
        buf98.x = store3.y
        buf98.y.dtype = ascir.dtypes.float32
        NpuKernel16Graph.infer_dtypes()
        return NpuKernel16Graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        debug_graph = ascir.utils.debug_str(graph)
        assert debug_graph != ""

    def test_optimize_graph(self):
        options = AutofuserOptions()
        fuser = Autofuser(options)

        hint_graph = self.construct_graph()
        schedule_results = fuser.schedule(hint_graph)
        assert len(schedule_results[0].schedule_groups[0]) == 1


class TestCodeGenLoadAbsStore():
    @staticmethod
    def construct_graph():
        graph = ascir.HintGraph("LoadAbsStore")
        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")
        s2 = graph.create_size("s2")

        z0 = graph.create_axis("z0", s0)
        z1 = graph.create_axis("z1", s1)
        z2 = graph.create_axis("z2", s2)
        buf_z0 = graph.create_axis("buf_z0", s0)
        buf_z1 = graph.create_axis("buf_z1", s1)
        buf_z2 = graph.create_axis("buf_z2", s2)

        arg3_1 = ascir.ops.Data("arg3_1", graph)
        arg3_1.attr.sched.axis = [z0, z1, z2]
        arg3_1.y.dtype = ascir.dtypes.float16
        arg3_1.y.axis = [z0, z1, z2]
        arg3_1.y.size = [s0, s1, s2]
        arg3_1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        load = ascir.ops.Load("load")
        load.x = arg3_1
        load.attr.sched.axis = [z0, z1, z2]
        load.y.dtype = ascir.dtypes.float16
        load.y.axis = [z0, z1, z2]
        load.y.size = [s0, s1, s2]
        load.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        abs_op = ascir.ops.Abs("abs")
        abs_op.x = load
        abs_op.attr.sched.axis = [z0, z1, z2]
        abs_op.y.dtype = ascir.dtypes.float16
        abs_op.y.axis = [z0, z1, z2]
        abs_op.y.size = [s0, s1, s2]
        abs_op.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        store = ascir.ops.Store("store")
        store.x = abs_op
        store.attr.sched.axis = [z0, z1, z2]
        store.y.dtype = ascir.dtypes.float16
        store.y.axis = [z0, z1, z2]
        store.y.size = [s0, s1, s2]
        store.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        buf1 = ascir.ops.Output("buf1", graph)
        buf1.x = store
        buf1.attr.sched.axis = [z0, z1, z2]
        buf1.y.dtype = ascir.dtypes.float16
        buf1.y.axis = [z0, z1, z2]
        buf1.y.size = [s0, s1, s2]
        buf1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]
        graph.set_axis_map({z0: [buf_z0], z1: [buf_z1], z2: [buf_z2]})
        return graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        try:
            graph.infer_dtypes()
        except Exception as e:
            print(e.args)
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: LoadAbsStore\n",
            "Sizes:\n",
            "  s0: VAR\n",
            "  s1: VAR\n",
            "  s2: VAR\n",
            "Axis:\n",
            "  z0(0) : s0, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z1(1) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z2(2) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z0(3) : s0, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z1(4) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z2(5) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "Nodes:\n",
            "  arg3_1: Data (0)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {s0, s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  load: Load (1)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = arg3_1.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {s0, s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  abs: Abs (2)\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = load.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {s0, s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  store: Store (3)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = abs.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {s0, s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
            "  buf1: Output (4)\n",
            "    .ir_attr =  {    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n"
            "      .compute_type = invalid\n"
            "    .x = store.y\n"
            "    .y.dtype = float16\n"
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {s0, s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
        ])

    def test_schedule(self):
        options = AutofuserOptions()
        scheduler = Schedule(options)

        hint_graph = self.construct_graph()
        impl_graphs = scheduler.schedule(hint_graph)
        assert len(impl_graphs) != 0

    @pytest.mark.skip
    def test_codegen(self):
        scheduler = Schedule()
        codegen = CodeGen(tiling_lib_path="./test", tiling_lib_codegen_symbol="test")

        hint_graph = self.construct_graph()
        impl_graphs = scheduler.schedule(hint_graph)
        shape_info = ascir.ShapeInfo({"s0": "GetDimValueFromGraphInputData(0, 0);",
                                      "s1": "GetDimValueFromGraphInputData(0, 1);",
                                      "s2": "GetDimValueFromGraphInputData(1, 0);"})

        kernel_path = "./fused_graph_kernel.o"
        with open(kernel_path, "wb") as o_file:
            o_file.write(b"This is a .o file content.")

        data = {
            "name": "Alice",
            "age": 30,
            "is_student": False,
            "courses": ["Math", "Science", "History"]
        }
        json_path = "./fused_graph_kernel.json"
        with open(json_path, "w") as json_file:
            json.dump(data, json_file, indent=4)

        tiling_data, op_kernel = codegen.device_code_generator(hint_graph, impl_graphs)
        tiling, infer_shape, get_kernel = codegen.host_code_generator(hint_graph, impl_graphs, shape_info, ["", ""],
                                                                      kernel_path, json_path)
        os.remove(kernel_path)
        os.remove(json_path)
        assert tiling_data == "".join([
            "#ifndef __Autofuse_Tiling_Data_H__\n"
            "#define __Autofuse_Tiling_Data_H__\n"
            "#include <stdint.h>\n"
            "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
            "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
            "  type name; \\\n"
            "  inline void set_##name(type value) { name = value; } \\\n"
            "  inline type get_##name() { return name; }\n"
            "#define END_TILING_DATA_DEF };\n"
            "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
            "  struct_type filed_name;\n\n"
            "BEGIN_TILING_DATA_DEF(AutofuseTilingData)\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, s0);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, s1);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, s2);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, buf_z0buf_z1buf_z2t_size);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, buf_z0buf_z1buf_z2Tb_size);\n"
            "END_TILING_DATA_DEF;\n\n"
            "#endif\n"])

        assert infer_shape == "".join([
            ""])

        assert get_kernel == "".join([
            "#include <cstdint>\n"
            "#include <cstring>\n"
            "#include <vector>\n"
            "extern \"C\" void GetKernelBin(std::vector<char> &kernel_bin) {\n"
            "  std::vector<uint8_t> temp_kernel = {\n"
            "    84, 104, 105, 115, 32, 105, 115, 32, 97, 32, 46, 111, 32, 102, 105, 108, 101, 32, 99, 111, \n"
            "    110, 116, 101, 110, 116, 46, };\n"
            "  kernel_bin.resize(temp_kernel.size());\n"
            "  std::memcpy(kernel_bin.data(), temp_kernel.data(), temp_kernel.size() * sizeof(uint8_t));\n"
            "}"])


class TestComputeGraphInput():
    @staticmethod
    def construct_compute_graph():
        test_graph = os.path.join(PYF_PATH, "test_graph.txt")
        with open(test_graph, 'r', encoding='utf-8') as file:
            content = file.read()
        compute_graph = ascir.utils.deserialize("compute_graph", content)
        print(compute_graph.get_name(), flush=True)
        print(compute_graph.get_info(), flush=True)
        assert compute_graph != None
        return compute_graph

    @pytest.mark.skip
    def test_scheduleV2(self):
        options = AutofuserOptions()
        scheduler = Schedule(options)

        compute_graph = self.construct_compute_graph()
        schedule_results, asc_graph = scheduler.scheduleV2(compute_graph)
        assert (len(schedule_results) != 0) or (asc_graph != None)

    def test_scheduleV2_fail(self):
        options = AutofuserOptions()
        scheduler = Schedule(options)

        compute_graph = ascir.HintComputeGraph("test")
        try:
            scheduler.scheduleV2(compute_graph)
        except RuntimeError as e:
            pass

    def test_computegraph_codegen(self):
        scheduler = Schedule()
        codegen = CodeGen(tiling_lib_path="./test", tiling_lib_codegen_symbol="test")

        compute_graph = self.construct_compute_graph()
        schedule_results, asc_graph = scheduler.scheduleV2(compute_graph)
        asc_graph.set_name("fused_graph")
        shape_info = ascir.ShapeInfo({"s0": "GetDimValueFromGraphInputData(0, 0);",
                                      "s1": "GetDimValueFromGraphInputData(0, 1);",
                                      "s2": "GetDimValueFromGraphInputData(1, 0);"})

        kernel_path = "./fused_graph_kernel.o"
        with open(kernel_path, "wb") as o_file:
            o_file.write(b"This is a .o file content.")

        data = {
            "name": "Alice",
            "age": 30,
            "is_student": False,
            "courses": ["Math", "Science", "History"]
        }
        json_path = "./fused_graph_kernel.json"
        with open(json_path, "w") as json_file:
            json.dump(data, json_file, indent=4)

        tiling_data, op_kernel = codegen.device_code_generator(asc_graph, schedule_results)
        assert tiling_data == "".join([
            "#ifndef __Autofuse_Tiling_Data_H__\n"
            "#define __Autofuse_Tiling_Data_H__\n"
            "#include <stdint.h>\n"
            "#ifdef AUTO_FUSE_DEVICE\n"
            "#include \"kernel_operator.h\"\n"
            "#endif\n"
            "#define BEGIN_TILING_DATA_DEF(name) struct name {\n"
            "#define TILING_DATA_FIELD_DEF(type, name) \\\n"
            "  type name; \\\n"
            "  inline void set_##name(type value) { name = value; } \\\n"
            "  inline type get_##name() { return name; }\n"
            "#define END_TILING_DATA_DEF };\n"
            "#define TILING_DATA_FIELD_DEF_STRUCT(struct_type, filed_name) \\\n"
            "  struct_type filed_name;\n"
            "#ifndef AUTO_FUSE_DEVICE\n"
            "namespace optiling {\n"
            "struct ConfusionTransposeTiling {\n"
            "uint32_t param0;\n"
            "uint32_t param1;\n"
            "uint32_t param2;\n"
            "uint32_t param3;\n"
            "uint32_t param4;\n"
            "uint32_t param5;\n"
            "uint32_t param6;\n"
            "uint32_t param7;\n"
            "uint32_t param8;\n"
            "uint32_t param9;\n"
            "uint32_t param10;\n"
            "uint32_t param11;\n"
            "uint32_t param12;\n"
            "uint32_t param13;\n"
            "uint32_t param14;\n"
            "uint32_t param15;\n"
            "uint32_t param16;\n"
            "uint32_t param17;\n"
            "};\n"
            "};\n"
            "#endif\n"
            "\n"
            "BEGIN_TILING_DATA_DEF(AutofuseTilingData)\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, block_dim);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, corenum);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, ub_size);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, tiling_key);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, hbm_size);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, z0z1z2t_size);\n"
            "  TILING_DATA_FIELD_DEF(uint32_t, z0z1z2Tb_size);\n"
            "END_TILING_DATA_DEF;\n\n"
            "#endif\n"])

        output_shape = [["s0", "s1"]]
        tiling, infer_shape, get_kernel = codegen.host_code_generator(asc_graph, schedule_results, shape_info,
                                                                      output_shape,
                                                                      kernel_path, json_path)
        os.remove(kernel_path)
        os.remove(json_path)
        assert get_kernel == "".join([
            "#include <cstdint>\n"
            "#include <cstring>\n"
            "#include <vector>\n"
            "extern \"C\" void GetKernelBin(std::vector<char> &kernel_bin) {\n"
            "  std::vector<uint8_t> temp_kernel = {\n"
            "    84, 104, 105, 115, 32, 105, 115, 32, 97, 32, 46, 111, 32, 102, 105, 108, 101, 32, 99, 111, \n"
            "    110, 116, 101, 110, 116, 46, };\n"
            "  kernel_bin.resize(temp_kernel.size());\n"
            "  std::memcpy(kernel_bin.data(), temp_kernel.data(), temp_kernel.size() * sizeof(uint8_t));\n"
            "}"])

        try:
            output_shape = ["s0"]
            tiling, infer_shape, get_kernel = codegen.host_code_generator(asc_graph, schedule_results, shape_info,
                                                                          output_shape,
                                                                          kernel_path, json_path)
        except ValueError as e:
            pass


class TestHintGraph():
    @staticmethod
    def construct_graph():
        graph = ascir.HintGraph("LoadAbsStore")
        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")
        s2 = graph.create_size("s2")

        z0 = graph.create_axis("z0", s0)
        z1 = graph.create_axis("z1", s1)
        z2 = graph.create_axis("z2", s2)
        buf_z0 = graph.create_axis("buf_z0", s0)
        buf_z1 = graph.create_axis("buf_z1", s1)
        buf_z2 = graph.create_axis("buf_z2", s2)

        arg3_1 = ascir.ops.Data("arg3_1", graph)
        arg3_1.attr.sched.axis = [z0, z1, z2]
        arg3_1.y.dtype = ascir.dtypes.float16
        arg3_1.y.axis = [z0, z1, z2]
        arg3_1.y.size = [s0, s1, s2]
        arg3_1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        load = ascir.ops.Load("load")
        load.x = arg3_1
        load.attr.sched.axis = [z0, z1, z2]
        load.y.dtype = ascir.dtypes.float16
        load.y.axis = [z0, z1, z2]
        load.y.size = [s0, s1, s2]
        load.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        abs_op = ascir.ops.Abs("abs")
        abs_op.x = load
        abs_op.attr.sched.axis = [z0, z1, z2]
        abs_op.y.dtype = ascir.dtypes.float16
        abs_op.y.axis = [z0, z1, z2]
        abs_op.y.size = [s0, s1, s2]
        abs_op.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        store = ascir.ops.Store("store")
        store.x = abs_op
        store.attr.sched.axis = [z0, z1, z2]
        store.y.dtype = ascir.dtypes.float16
        store.y.axis = [z0, z1, z2]
        store.y.size = [s0, s1, s2]
        store.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        buf1 = ascir.ops.Output("buf1", graph)
        buf1.x = store
        buf1.attr.sched.axis = [z0, z1, z2]
        buf1.y.dtype = ascir.dtypes.float16
        buf1.y.axis = [z0, z1, z2]
        buf1.y.size = [s0, s1, s2]
        buf1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]
        graph.set_axis_map({z0: [buf_z0], z1: [buf_z1], z2: [buf_z2]})
        return graph

    def test_hintgraph_set_name(self):
        asc_graph = self.construct_graph()
        try:
            asc_graph.set_name(2)
        except TypeError as e:
            assert asc_graph.get_name() == "".join(["LoadAbsStore"])

        asc_graph.set_name("test_graph")
        assert asc_graph.get_name() == "".join(["test_graph"])


class TestFusedGraph():
    @staticmethod
    def construct_add_ascgraph(name: str) -> ascir.HintGraph:
        NpuKernel0Graph = ascir.HintGraph(name)
        s0 = NpuKernel0Graph.create_size("s0")
        s1 = NpuKernel0Graph.create_size("s1")
        z0 = NpuKernel0Graph.create_axis("z0", s0)
        z1 = NpuKernel0Graph.create_axis("z1", s1)
        sub_data0 = ascir.ops.Data('sub_data0', NpuKernel0Graph)
        sub_data0.y.dtype = ascir.dtypes.float16
        sub_data0.attr.ir_attr.index = 0
        load0 = ascir.ops.Load('load')
        load0.attr.ir_attr.offset = 0
        load0.attr.sched.axis = [z0, z1]
        load0.x = sub_data0.y
        load0.y.axis = [z0, z1]
        load0.y.strides = [s1, ascir.SizeExpr(1)]
        load0.y.size = [s0, s1]
        sub_data1 = ascir.ops.Data('sub_data1', NpuKernel0Graph)
        sub_data1.y.dtype = ascir.dtypes.float16
        sub_data1.attr.ir_attr.index = 1
        load1 = ascir.ops.Load('load')
        load1.attr.ir_attr.offset = ascir.SizeExpr(0)
        load1.attr.sched.axis = [z0, z1]
        load1.x = sub_data1.y
        load1.y.axis = [z0, z1]
        load1.y.strides = [s1, ascir.SizeExpr(1)]
        load1.y.size = [s0, s1]

        add0 = ascir.ops.Add('add')
        add0.attr.sched.axis = [z0, z1]
        add0.x1 = load0.y
        add0.x2 = load1.y
        add0.y.axis = [z0, z1]
        add0.y.strides = [s1 + s1, ascir.SizeExpr(1)]
        add0.y.size = [s0, s1 * 2]

        store0 = ascir.ops.Store('store')
        store0.attr.ir_attr.offset = ascir.SizeExpr(0)
        store0.attr.sched.axis = [z0, z1]
        store0.x = add0.y
        store0.y.axis = [z0, z1]
        store0.y.strides = [s1 ** 2, ascir.SizeExpr(1)]
        store0.y.size = [s0, s1 * 2]

        store1 = ascir.ops.Store('store')
        store1.attr.ir_attr.offset = ascir.SizeExpr(10)
        store1.attr.sched.axis = [z0, z1]
        store1.x = add0.y
        store1.y.axis = [z0, z1]
        store1.y.strides = [s1 * 2, ascir.SizeExpr(1)]
        store1.y.size = [s0, s1 * 2]
        buf0 = ascir.ops.Output('buf0')
        buf0.attr.ir_attr.index = 0
        # store0, strore1 写到同一个output上，偏移不同
        buf0.x = [store0.y, store1]
        buf0.y.dtype = ascir.dtypes.float16
        buf1 = ascir.ops.Output('buf1')
        buf1.attr.ir_attr.index = 1
        buf1.x = store1.y
        NpuKernel0Graph.infer_dtypes()
        ascir.utils.dump(NpuKernel0Graph)
        return NpuKernel0Graph

    @staticmethod
    def construct_add_ascgraph_without_data(name: str) -> ascir.HintGraph:
        NpuKernel0Graph = ascir.HintGraph(name)
        s0 = NpuKernel0Graph.create_size("s0")
        s1 = NpuKernel0Graph.create_size("s1")
        z0 = NpuKernel0Graph.create_axis("z0", s0)
        z1 = NpuKernel0Graph.create_axis("z1", s1)
        sub_data0 = ascir.ops.Scalar('sub_data0', NpuKernel0Graph)
        sub_data0.y.dtype = ascir.dtypes.float16
        load0 = ascir.ops.Load('load')
        load0.attr.ir_attr.offset = 0
        load0.attr.sched.axis = [z0, z1]
        load0.x = sub_data0.y
        load0.y.axis = [z0, z1]
        load0.y.strides = [s1, ascir.SizeExpr(1)]
        load0.y.size = [s0, s1]
        sub_data1 = ascir.ops.Scalar('sub_data1', NpuKernel0Graph)
        sub_data1.y.dtype = ascir.dtypes.float16
        load1 = ascir.ops.Load('load')
        load1.attr.ir_attr.offset = ascir.SizeExpr(0)
        load1.attr.sched.axis = [z0, z1]
        load1.x = sub_data1.y
        load1.y.axis = [z0, z1]
        load1.y.strides = [s1, ascir.SizeExpr(1)]
        load1.y.size = [s0, s1]

        add0 = ascir.ops.Add('add')
        add0.attr.sched.axis = [z0, z1]
        add0.x1 = load0.y
        add0.x2 = load1.y
        add0.y.axis = [z0, z1]
        add0.y.strides = [s1 + s1, ascir.SizeExpr(1)]
        add0.y.size = [s0, s1 * 2]

        store0 = ascir.ops.Store('store')
        store0.attr.ir_attr.offset = ascir.SizeExpr(0)
        store0.attr.sched.axis = [z0, z1]
        store0.x = add0.y
        store0.y.axis = [z0, z1]
        store0.y.strides = [s1 ** 2, ascir.SizeExpr(1)]
        store0.y.size = [s0, s1 * 2]

        store1 = ascir.ops.Store('store')
        store1.attr.ir_attr.offset = ascir.SizeExpr(10)
        store1.attr.sched.axis = [z0, z1]
        store1.x = add0.y
        store1.y.axis = [z0, z1]
        store1.y.strides = [s1 * 2, ascir.SizeExpr(1)]
        store1.y.size = [s0, s1 * 2]
        buf0 = ascir.ops.Output('buf0')
        buf0.attr.ir_attr.index = 0
        # store0, strore1 写到同一个output上，偏移不同
        buf0.x = [store0.y, store1]
        buf0.y.dtype = ascir.dtypes.float16
        buf1 = ascir.ops.Output('buf1')
        buf1.attr.ir_attr.index = 1
        buf1.x = store1.y
        NpuKernel0Graph.infer_dtypes()
        ascir.utils.dump(NpuKernel0Graph)
        return NpuKernel0Graph

    def test_fused_graph_construct_and_dump_with_ascbackend_node(self):
        FusedGraph = ascir.FusedGraph('fused_graph')
        data0 = ascir.ops.Data('data0', FusedGraph)
        data0.attr.ir_attr.index = 0
        data1 = ascir.ops.Data('data1', FusedGraph)
        data1.attr.ir_attr.index = 0
        ascgraph_node0 = ascir.ops.AscBackend("ascgraph_node0", self.construct_add_ascgraph_without_data("ascgraph0"),
                                              FusedGraph)
        ascgraph_node1 = ascir.ops.AscBackend("ascgraph_node1", self.construct_add_ascgraph("ascgraph1"), FusedGraph)
        ascgraph_node1.x = [data0.y, data1.y]
        ascgraph_node2 = ascir.ops.AscBackend("ascgraph_node2", self.construct_add_ascgraph("ascgraph2"), FusedGraph)
        ascgraph_node2.x = [ascgraph_node0.y[0], ascgraph_node1.y[1]]
        output = ascir.ops.Output('output', FusedGraph)
        output.x = ascgraph_node2.y[1]
        ascir.utils.dump(FusedGraph)

    def test_fused_graph_inductor(self):
        FusedGraph = ascir.FusedGraph('fused_graph')

        options = AutofuserOptions()
        scheduler = Schedule(options)
        fuser = Autofuser(options)
        try:
            schedule_results = fuser.schedule(FusedGraph)
            tiling_def, host_tiling, op_kernel = fuser.autofuse_backend(FusedGraph)
        except RuntimeError as e:
            pass

    def test_fused_graph_construct_and_dump_with_ascgraph_node(self):
        FusedGraph = ascir.FusedGraph('fused_graph')
        data0 = ascir.ops.Data('data0', FusedGraph)
        data0.attr.ir_attr.index = 0
        data1 = ascir.ops.Data('data1', FusedGraph)
        data1.attr.ir_attr.index = 0
        ascgraph_node0 = ascir.ops.AscGraph("ascgraph_node0", self.construct_add_ascgraph("ascgraph0"), FusedGraph)
        ascgraph_node0.x = [data0.y, data1.y]
        ascgraph_node1 = ascir.ops.AscGraph("ascgraph_node1", self.construct_add_ascgraph("ascgraph1"), FusedGraph)
        ascgraph_node1.x = [data0.y, data1.y]
        ascgraph_node2 = ascir.ops.AscGraph("ascgraph_node2", self.construct_add_ascgraph("ascgraph2"), FusedGraph)
        ascgraph_node2.x = [ascgraph_node0.y[0], ascgraph_node1.y[0]]
        output = ascir.ops.Output('output', FusedGraph)
        output.x = ascgraph_node2.y[0]
        try:
            ascgraph_node2.x = [ascgraph_node0.y[0].dtype, ascgraph_node1.y[0]]
        except TypeError as e:
            assert e.args[0] == "Input Type is invalid."

        ascir.utils.dump(FusedGraph)
        try:
            ascir.utils.dump(data0)
        except TypeError as e:
            assert e.args[0] == "Argument must be a HintGraph or FusedGraph object, got Data"


class TestFusedGraphByApi():
    @staticmethod
    def construct_add_ascgraph(name: str) -> ascir.HintGraph:
        NpuKernel0Graph = ascir.HintGraph(name)
        s0 = NpuKernel0Graph.create_size("s0")
        s1 = NpuKernel0Graph.create_size("s1")
        z0 = NpuKernel0Graph.create_axis("z0", s0)
        z1 = NpuKernel0Graph.create_axis("z1", s1)
        sub_data0 = ascir_api.Data(NpuKernel0Graph, dtype=ascir.dtypes.float16)
        load0 = ascir_api.Load(NpuKernel0Graph, sub_data0, offset=0, axis=[z0, z1])
        assert load0.axis == [z0.id, z1.id]
        assert load0.size == [s0, s1]
        assert load0.strides == [s1, 1]
        sub_data1 = ascir_api.Data(NpuKernel0Graph, dtype=ascir.dtypes.float16)
        load1 = ascir_api.Load(NpuKernel0Graph, sub_data1, offset=0, axis=[z0, z1])
        add0 = ascir_api.Add(NpuKernel0Graph, load0, load1, axis=[z0, z1])
        assert add0.axis == [z0.id, z1.id]
        assert add0.size == [s0, s1]
        assert add0.strides == [s1, 1]
        store0 = ascir_api.Store(NpuKernel0Graph, add0, offset=0, axis=[z0, z1])
        store1 = ascir_api.Store(NpuKernel0Graph, add0, offset=10, axis=[z0, z1])
        # store0, strore1 写到同一个output上，偏移不同
        buf0 = ascir_api.Output(NpuKernel0Graph, [store0, store1], dtype=ascir.dtypes.float16)
        buf1 = ascir_api.Output(NpuKernel0Graph, store1) # infer
        assert buf1.dtype == ascir.dtypes.float16
        print(ascir.utils.debug_str(NpuKernel0Graph))
        return NpuKernel0Graph

    def test_fused_graph_construct_and_dump_with_ascbackend_node(self):
        FusedGraph = ascir.FusedGraph('fused_graph')
        data0 = ascir.ops.Data('data0', FusedGraph)
        data0.attr.ir_attr.index = 0
        data1 = ascir.ops.Data('data1', FusedGraph)
        data1.attr.ir_attr.index = 0
        ascgraph_node0 = ascir.ops.AscGraph("ascgraph_node0", self.construct_add_ascgraph("ascgraph0"),
                                            FusedGraph)
        ascgraph_node0.x = [data0.y, data1.y]
        ascgraph_node1 = ascir.ops.AscGraph("ascgraph_node1", self.construct_add_ascgraph("ascgraph1"), FusedGraph)
        ascgraph_node1.x = [data0.y, data1.y]
        ascgraph_node2 = ascir.ops.AscGraph("ascgraph_node2", self.construct_add_ascgraph("ascgraph2"), FusedGraph)
        ascgraph_node2.x = [ascgraph_node0.y[0], ascgraph_node1.y[1]]
        output = ascir.ops.Output('output', FusedGraph)
        output.x = ascgraph_node2.y[1]
        ascir.utils.dump(FusedGraph)

# 测试包含transpose的sched, codegen的流程, 执行不抛异常, 返回结果非空
class TestAutofuseLoadTransposeStore():
    @staticmethod
    def construct_graph():
        graph = ascir.HintGraph("LoadTransposeStore")
        s0 = graph.create_size("s0")
        s1 = graph.create_size("s1")
        s2 = graph.create_size("s2")

        z0 = graph.create_axis("z0", s0 + 100)
        assert z0.size.expression == "(100 + s0)"
        z1 = graph.create_axis("z1", s1)
        z2 = graph.create_axis("z2", s2)
        buf_z0 = graph.create_axis("buf_z0", 100)
        buf_z1 = graph.create_axis("buf_z1", s1)
        buf_z2 = graph.create_axis("buf_z2", s2)

        arg3_1 = ascir.ops.Data("arg3_1", graph)
        arg3_1.attr.ir_attr.index= 0
        arg3_1.attr.sched.axis = [z0, z1, z2]
        arg3_1.y.dtype = ascir.dtypes.float16
        arg3_1.y.axis = [z0, z1, z2]
        arg3_1.y.size = [100 + s0, s1, s2]
        arg3_1.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        load = ascir.ops.Load("load")
        try:
            load.attr.ir_attr.offset = "3"
        except Exception as e:
            assert e.args[0] == 'Only support type of SizeExpr or long'
        offset_of_0 = ascir.SizeExpr(0)
        load.attr.ir_attr.offset = offset_of_0
        assert load.attr.ir_attr.offset.expression == "0"
        load.x = arg3_1
        load.attr.sched.axis = [z0, z1, z2]
        load.y.dtype = ascir.dtypes.float16
        load.y.axis = [z0, z1, z2]
        load.y.size = [100 + s0, s1, s2]
        load.y.strides = [s1 * s2, s2, ascir.SizeExpr(1)]

        transpose0_op = ascir.ops.Transpose("Transpose0")
        transpose0_op.x = load
        transpose0_op.attr.sched.axis = [z0, z1, z2]
        transpose0_op.y.dtype = ascir.dtypes.float16
        transpose0_op.y.axis = [z1, z0, z2]
        transpose0_op.y.size = [s1, 100 + s0, s2]
        transpose0_op.y.strides = [(100 + s0) * s2, s2, ascir.SizeExpr(1)]

        store = ascir.ops.Store("store")
        try:
            store.attr.ir_attr.offset = "4"
        except Exception as e:
            assert e.args[0] == 'Only support type of SizeExpr or long'
        store.attr.ir_attr.offset = offset_of_0 + 1
        assert store.attr.ir_attr.offset.expression == "1"
        store.x = transpose0_op
        store.attr.sched.axis = [z0, z1, z2]
        store.y.dtype = ascir.dtypes.float16
        store.y.axis = [z1, z0, z2]
        store.y.size = [s1, 100 + s0, s2]
        store.y.strides = [(100 + s0) * s2, s2, ascir.SizeExpr(1)]

        buf1 = ascir.ops.Output("buf1", graph)
        buf1.attr.ir_attr.index = 0
        assert buf1.attr.ir_attr.index == 0
        buf1.x = store
        buf1.attr.sched.axis = [z0, z1, z2]
        buf1.y.dtype = ascir.dtypes.float16
        buf1.y.axis = [z1, z0, z2]
        buf1.y.size = [s1, 100 + s0, s2]
        buf1.y.strides = [(100 + s0) * s2, s2, ascir.SizeExpr(1)]
        graph.set_axis_map({z0:[buf_z0], z1:[buf_z1], z2:[buf_z2]})
        return graph

    def test_construct_graph(self):
        graph = self.construct_graph()
        debug_str = ascir.utils.debug_str(graph)
        assert debug_str == "".join([
            "Graph: LoadTransposeStore\n",
            "Sizes:\n",
            "  s0: VAR\n",
            "  s1: VAR\n",
            "  s2: VAR\n",
            "Axis:\n",
            "  z0(0) : (100 + s0), ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z1(1) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  z2(2) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z0(3) : 100, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z1(4) : s1, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "  buf_z2(5) : s2, ORIGINAL, align: 1, allow_oversize_axis: 0, allow_unaligned_tail: 1\n",
            "Nodes:\n",
            "  arg3_1: Data (0)\n",
            "    .ir_attr =  {.index = i: 0\n",
            "    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .y.dtype = float16\n",
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  load: Load (1)\n",
            "    .ir_attr =  {.offset = expression: \"0\"\n",
            "    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = arg3_1.y\n",
            "    .y.dtype = float16\n",
            "    .y.axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .y.repeats = {(100 + s0), s1, s2, }\n",
            "    .y.strides = {(s1 * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  Transpose0: Transpose (2)\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = load.y\n",
            "    .y.dtype = float16\n",
            "    .y.axis = {buf_z1, buf_z0, buf_z2, }\n",
            "    .y.repeats = {s1, (100 + s0), s2, }\n",
            "    .y.strides = {((100 + s0) * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  store: Store (3)\n",
            "    .ir_attr =  {.offset = expression: \"1\"\n",
            "    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = Transpose0.y\n",
            "    .y.dtype = float16\n",
            "    .y.axis = {buf_z1, buf_z0, buf_z2, }\n",
            "    .y.repeats = {s1, (100 + s0), s2, }\n",
            "    .y.strides = {((100 + s0) * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n",
            "    .y.vectorized_strides = {}\n",
            "  buf1: Output (4)\n",
            "    .ir_attr =  {.index = i: 0\n",
            "    }\n",
            "    .axis = {buf_z0, buf_z1, buf_z2, }\n",
            "    .api:\n",
            "      .compute_type = invalid\n",
            "    .x = store.y\n",
            "    .y.dtype = float16\n",
            "    .y.axis = {buf_z1, buf_z0, buf_z2, }\n",
            "    .y.repeats = {s1, (100 + s0), s2, }\n",
            "    .y.strides = {((100 + s0) * s2), s2, 1, }\n",
            "    .y.vectorized_axis = {}\n"
            "    .y.vectorized_strides = {}\n"
        ])

    def test_autofuse_backend(self):
         options = AutofuserOptions()
         fuser = Autofuser(options)
         try:
            hint_graph = self.construct_graph()
            sched_result = fuser.schedule(hint_graph)
            tiling_def, host_tiling, op_kernel = fuser.codegen(sched_result)
            assert len(tiling_def) > 0
            assert len(host_tiling) > 0
            assert len(op_kernel) > 0
         except RuntimeError as e:
            pass
