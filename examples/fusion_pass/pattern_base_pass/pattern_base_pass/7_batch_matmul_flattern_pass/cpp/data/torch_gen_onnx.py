#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
import torch.nn as nn


class BatchMatMulSharedWeight(nn.Module):
    def forward(self, x, w):
        return torch.bmm(x, w.unsqueeze(0).expand(x.size(0), -1, -1))


def convert():
    batch_size = 4
    m = 3
    k = 5
    n = 2
    
    model = BatchMatMulSharedWeight()
    model.eval()
    
    x = torch.randn(batch_size, m, k)
    w = torch.randn(k, n)
    
    torch.onnx.export(model, (x, w), "model.onnx", do_constant_folding=False,
                      input_names=['x', 'w'],
                      output_names=['output'],
                      opset_version=13)


if __name__ == "__main__":
    convert()