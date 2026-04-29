#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

import torch
import torch.nn as nn


class BatchMatMulModel(nn.Module):
    def forward(self, x, w):
        return torch.matmul(x, w)


def convert():
    batch_size = -1  # 动态batch
    m = 3
    k = 5
    n = 2
    
    model = BatchMatMulModel()
    model.eval()
    
    x = torch.randn(1, m, k)
    w = torch.randn(k, n)
    
    dynamic_axes = {
        'x': {0: 'batch_size'},  # batch维度动态
        'output': {0: 'batch_size'}
    }
    
    torch.onnx.export(model, (x, w), "model_dynamic.onnx", do_constant_folding=False,
                      input_names=['x', 'w'],
                      output_names=['output'],
                      dynamic_axes=dynamic_axes,
                      opset_version=13)
    
    print("Generated dynamic batch ONNX model: model_dynamic.onnx")
    print("Dynamic dimensions: batch=-1, m=3, k=5, n=2")


if __name__ == "__main__":
    convert()