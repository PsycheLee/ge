# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import os
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

#环境校验
assert torch.npu.is_available(), "NPU is not available!"
assert torch.__version__ >= "1.0.0", "PyTorch version must >= 1.0.0!"

#加载自定义算子库（兼容不同路径）
lib_path = os.path.join(os.path.dirname(__file__), "../build/libascendc_add_custom.so")
if not os.path.exists(lib_path):
    lib_path = "libascendc_add_custom.so"
torch.ops.load_library(lib_path)

class TestCustomAdd(TestCase):
    def test_add_custom_ops(self):
        length = [8, 2048]
        x = torch.rand(length, device='cpu', dtype=torch.float16)
        y = torch.rand(length, device='cpu', dtype=torch.float16)
        output = torch.ops.ascendc_ops.ascendc_add(x.npu(), y.npu())
        cpuout = torch.add(x, y)
        self.assertRtolEqual(output, cpuout)

if __name__ == "__main__":
    run_tests()