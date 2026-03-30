# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import ctypes
import os
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
import torchair
from torchair import register_fx_node_ge_converter
from torchair.ge import Tensor, TensorSpec

assert torch.npu.is_available(), "NPU is not available!"

# 加载自定义算子库
lib_path = os.path.join(os.path.dirname(__file__), "../tilelang_add_kernel/build/libtilelang_add_stub.so")
if not os.path.exists(lib_path):
    lib_path = "libtilelang_add_stub.so"
torch.ops.load_library(lib_path)

#（完成GE 算子注册）
codegen_lib_path = "/mnt/workspace/gitCode/ge/examples/custom_op/tilelang_add_csutom/delegate_codegen/build/libcust_opapi.so"
#codegen_lib_path = "../tilelang_add_ge_codegen//build/libtilelang_add_ge_codegen.so"
lib = ctypes.CDLL(codegen_lib_path)


# 注册 torchair FX converter：
# 图模式下 torchair 捕获 FX 图后，将 tilelang_op.tilelang_add 节点转换为 GE TilelangAdd 算子
# @register_fx_node_ge_converter(torch.ops.tilelang_op.tilelang_add.default)
# def convert_tilelang_op_tilelang_add(x: Tensor, y: Tensor, meta_outputs: TensorSpec = None):
#     return torchair.ge.custom_op(
#         "TilelangAdd",
#         inputs={"x": x, "y": y},
#         outputs=["z"],
#     )


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.ops.tilelang_op.tilelang_add(x, y)


class TestCpuCustomAdd(TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.shape = [8, 2048]
        self.dtype = torch.float32
        self.rtol = 1e-4
        self.atol = 1e-4

    # def test_eager_mode(self):
    #     """Eager 模式：NPU tensor 调用，触发 PrivateUse1 dispatch key"""
    #     x_cpu = torch.rand(self.shape, dtype=self.dtype)
    #     y_cpu = torch.rand(self.shape, dtype=self.dtype)

    #     z_npu = torch.ops.tilelang_op.tilelang_add(x_cpu.npu(), y_cpu.npu())

    #     z_ref = torch.add(x_cpu, y_cpu)
    #     torch.testing.assert_close(z_npu.cpu(), z_ref, rtol=self.rtol, atol=self.atol,
    #                                msg="[Eager] Numerical mismatch")

    def test_graph_mode(self):
        """图模式：torch.compile(fullgraph=True) + torchair NPU backend

        fullgraph=True：要求整个 forward 能被捕获为单一完整 FX 图，
        若存在 graph break 则报错，确保自定义算子的 Meta 实现和 converter 都正确注册。

        完整调用链：
          torch.compile(fullgraph=True) 捕获完整 FX 图
          -> torchair converter 将 tilelang_op.tilelang_add 转为 GE TilelangAdd
          -> GE 执行 TilelangAdd::Execute
          -> Dispatcher(NPU key) 调用 tilelang_op::tiling_add_npu_impl
        """
        model = Model().npu()

        config = torchair.CompilerConfig()
        npu_backend = torchair.get_npu_backend(compiler_config=config)
        compiled_model = torch.compile(model, backend=npu_backend, fullgraph=True, dynamic=True)
        #compiled_model = torch.compile(model, backend=npu_backend, fullgraph=True)

        x_cpu = torch.rand(self.shape, dtype=self.dtype)
        y_cpu = torch.rand(self.shape, dtype=self.dtype)

        z_npu = compiled_model(x_cpu.npu(), y_cpu.npu())
        z_ref = torch.add(x_cpu, y_cpu)
        torch.testing.assert_close(z_npu.cpu(), z_ref, rtol=self.rtol, atol=self.atol, msg="[Graph] Numerical mismatch")

if __name__ == "__main__":
    run_tests()
