#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""生成全动态ONNX模型（b/m/k/n全动态）"""

import torch
import torch.nn as nn


class BatchMatMulModel(nn.Module):
    def forward(self, x, w):
        return torch.matmul(x, w)


def convert():
    model = BatchMatMulModel()
    model.eval()
    
    # 使用batch=1, m=3, k=5, n=2的示例数据
    x = torch.randn(1, 3, 5)
    w = torch.randn(5, 2)
    
    dynamic_axes = {
        'x': {0: 'batch_size', 1: 'm_size', 2: 'k_size'},
        'w': {0: 'k_size', 1: 'n_size'},
        'output': {0: 'batch_size', 1: 'm_size', 2: 'n_size'}
    }
    
    torch.onnx.export(model, (x, w), "model_all_dynamic.onnx",
                      do_constant_folding=False,
                      input_names=['x', 'w'],
                      output_names=['output'],
                      dynamic_axes=dynamic_axes,
                      opset_version=13)
    
    print("Generated all-dynamic ONNX: model_all_dynamic.onnx")
    print("Dynamic dims: batch=-1, m=-1, k=-1, n=-1")


if __name__ == "__main__":
    convert()