#!/usr/bin/python3
# coding=utf-8
# 遵循CANN Open Software License Agreement Version 2.0协议
import sys
import os
import torch
import torch_npu

# 环境校验
assert torch.npu.is_available(), "NPU is not available!"
assert torch.__version__ >= "2.0.0", "PyTorch version must >= 2.0.0!"

# 加载自定义算子库（兼容不同路径）
lib_path = os.path.join(os.path.dirname(__file__), "build/libascendc_ops.so")
if not os.path.exists(lib_path):
    lib_path = "libascendc_ops.so"
torch.ops.load_library(lib_path)

from torch_npu.testing.testcase import TestCase, run_tests

class TestCustomAdd(TestCase):
    def setUp(self):
        # 固定随机种子，保证结果可复现
        torch.manual_seed(42)
        self.shape = (8, 2048)
        self.dtype = torch.float16

    def test_add_custom_ops(self):
        # 生成CPU输入张量
        x_cpu = torch.rand(self.shape, dtype=self.dtype)
        y_cpu = torch.rand(self.shape, dtype=self.dtype)

        # 拷贝到NPU
        x_npu = x_cpu.npu()
        y_npu = y_cpu.npu()

        # 调用自定义算子
        z_npu = torch.ops.ascendc_ops.ascendc_add(x_npu, y_npu)
        z_cpu = z_npu.cpu()

        # CPU标准加法作为基准
        z_ref = torch.add(x_cpu, y_cpu)

        # 精度校验（float16允许1e-3的误差）
        self.assertRtolEqual(z_cpu, z_ref, rtol=1e-3, atol=1e-3)
        print("Custom Add operator accuracy check passed!")

    def test_invalid_input(self):
        # 测试异常输入（形状不匹配）
        x = torch.rand((8, 2048), dtype=self.dtype).npu()
        y = torch.rand((8, 1024), dtype=self.dtype).npu()
        with self.assertRaises(RuntimeError):
            torch.ops.ascendc_ops.ascendc_add(x, y)
        print("Invalid input shape test passed!")

if __name__ == "__main__":
    # 运行测试
    run_tests()
