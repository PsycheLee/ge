#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd 2025. All rights reserved.

import torch
import torch.nn as nn
import torch_npu
import torchair


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        z = torch.add(x, 0.0)
        return torch.add(z, y)


if __name__ == "__main__":
    model = Model()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    x = torch.randn(2, 2)
    y = torch.randn(2, 2)
    model = torch.compile(model, backend=npu_backend)
    res = model(x, y)
    print(res)
