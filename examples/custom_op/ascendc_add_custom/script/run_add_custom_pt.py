# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import logging
import torch
import torch_npu
import numpy as np

logging.basicConfig(level=logging.INFO)
ATOL = 0.001
RTOL = 0.001

def main():
    # 加载PyTorch自定义算子
    custom_op = torch.load_library(os.path.join("../pytorch/outputs/libcustom_ops_pt.so"))

    # 构造输入数据（NPU张量）
    shape = (8, 2048)
    x = torch.randn(shape, dtype=torch.float32).npu()
    y = torch.randn(shape, dtype=torch.float32).npu()

    # PyTorch原生加法（基准）
    torch_z = torch.add(x, y)

    # AscendC自定义算子加法
    ac_z = custom_op.add_custom(x, y)

    # 结果校验
    torch_z_cpu = torch_z.cpu().numpy()
    ac_z_cpu = ac_z.cpu().numpy()
    cmp_result = np.allclose(torch_z_cpu, ac_z_cpu, atol=ATOL, rtol=RTOL)

    if cmp_result:
        logging.info("The result of pt and ac is the same.")
    else:
        logging.info("The result of pt and ac is different.")

if __name__ == '__main__':
    # 初始化NPU
    torch.npu.set_device(0)
    main()
