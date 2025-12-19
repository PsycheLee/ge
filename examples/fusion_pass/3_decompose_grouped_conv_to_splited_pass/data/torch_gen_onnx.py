#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd 2025. All rights reserved.

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.grouped_conv = nn.Conv2d(6, 6, 3, 3, 0, groups=3, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=3, padding=0)

    def forward(self, x):
        x = self.grouped_conv(x)
        x = self.pool(x)
        return x


def convert():
    model = Model()
    model.eval()
    x = torch.randn(1, 6, 9, 9)
    torch.onnx.export(model, (x,), "model.onnx", opset_version=11, do_constant_folding=False)


if __name__ == "__main__":
    convert()
