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
        self.grouped_conv = nn.Conv2d(3, 3, 3, 3, 0, groups=3, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=3, padding=0)

    def forward(self, x):
        x = self.grouped_conv(x)
        x = self.pool(x)
        return x


if __name__ == "__main__":
    model = Model()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)

    x = torch.randn(1, 3, 9, 9)
    model = torch.compile(model, backend=npu_backend)
    res = model(x)
    print(res)
