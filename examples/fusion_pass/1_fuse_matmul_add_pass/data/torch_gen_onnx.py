#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd 2025. All rights reserved.

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y, z):
        return torch.add(torch.matmul(x, y), z)


def convert():
    model = Model()
    model.eval()
    x, y = torch.randn(2, 3), torch.randn(3, 2)
    z = torch.randn(2, 2)
    torch.onnx.export(model, (x, y, z), "model.onnx", opset_version=11, do_constant_folding=False)


if __name__ == "__main__":
    convert()
