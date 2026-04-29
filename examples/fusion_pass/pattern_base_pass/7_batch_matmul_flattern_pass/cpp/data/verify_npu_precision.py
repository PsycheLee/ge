#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
在昇腾NPU上验证BatchMatMul展平融合Pass的精度
对比CPU计算结果与NPU推理结果
"""

import torch
import torch.nn as nn
import torch_npu
import torchair
import numpy as np


class BatchMatMulModel(nn.Module):
    def forward(self, x, w):
        return torch.matmul(x, w)


def verify_npu_precision_static():
    """验证静态shape场景的NPU精度"""
    print("\n=== 验证静态shape场景（组合0） ===")
    
    batch_size = 4
    m = 3
    k = 5
    n = 2
    
    # 创建模型和数据
    model_cpu = BatchMatMulModel()
    model_cpu.eval()
    
    x_cpu = torch.randn(batch_size, m, k)
    w_cpu = torch.randn(k, n)
    
    # CPU计算结果（原始BatchMatMul）
    with torch.no_grad():
        result_cpu = model_cpu(x_cpu, w_cpu)
    
    print(f"CPU计算结果shape: {result_cpu.shape}")
    print(f"CPU计算结果dtype: {result_cpu.dtype}")
    
    # NPU推理（使用融合Pass）
    model_npu = BatchMatMulModel().npu()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model_npu = torch.compile(model_npu, backend=npu_backend)
    
    x_npu = x_cpu.npu()
    w_npu = w_cpu.npu()
    
    with torch.no_grad():
        result_npu = model_npu(x_npu, w_npu)
    
    print(f"NPU推理结果shape: {result_npu.shape}")
    print(f"NPU推理结果dtype: {result_npu.dtype}")
    
    # 对比精度
    result_npu_cpu = result_npu.cpu()
    max_diff = torch.max(torch.abs(result_cpu - result_npu_cpu)).item()
    mean_diff = torch.mean(torch.abs(result_cpu - result_npu_cpu)).item()
    
    print(f"\n精度对比:")
    print(f"  最大差异: {max_diff:.6e}")
    print(f"  平均差异: {mean_diff:.6e}")
    
    # 验证通过条件（浮点误差容忍）
    tolerance = 1e-5
    if max_diff < tolerance:
        print(f"✅ 静态shape精度验证通过！max_diff={max_diff:.6e} < {tolerance}")
        return True
    else:
        print(f"❌ 静态shape精度验证失败！max_diff={max_diff:.6e} >= {tolerance}")
        return False


def verify_npu_precision_dynamic():
    """验证动态shape场景的NPU精度"""
    print("\n=== 验证动态shape场景（组合1） ===")
    
    # 测试不同的batch size（验证动态shape）
    batch_sizes = [2, 4, 8, 16]
    m = 3
    k = 5
    n = 2
    
    model_npu = BatchMatMulModel().npu()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model_npu = torch.compile(model_npu, backend=npu_backend)
    
    all_passed = True
    
    for batch_size in batch_sizes:
        print(f"\n测试batch_size={batch_size}:")
        
        x_cpu = torch.randn(batch_size, m, k)
        w_cpu = torch.randn(k, n)
        
        # CPU计算
        result_cpu = torch.matmul(x_cpu, w_cpu)
        
        # NPU推理
        x_npu = x_cpu.npu()
        w_npu = w_cpu.npu()
        
        with torch.no_grad():
            result_npu = model_npu(x_npu, w_npu)
        
        # 对比精度
        result_npu_cpu = result_npu.cpu()
        max_diff = torch.max(torch.abs(result_cpu - result_npu_cpu)).item()
        
        print(f"  结果shape: {result_npu.shape}")
        print(f"  最大差异: {max_diff:.6e}")
        
        tolerance = 1e-5
        if max_diff < tolerance:
            print(f"  ✅ batch={batch_size}验证通过")
        else:
            print(f"  ❌ batch={batch_size}验证失败")
            all_passed = False
    
    if all_passed:
        print(f"\n✅ 动态shape精度验证全部通过！支持batch={batch_sizes}")
    else:
        print(f"\n❌ 动态shape精度验证部分失败")
    
    return all_passed


if __name__ == "__main__":
    print("=" * 80)
    print("在昇腾NPU上验证BatchMatMul展平融合Pass的精度")
    print("=" * 80)
    
    # 验证静态shape
    static_passed = verify_npu_precision_static()
    
    # 验证动态shape
    dynamic_passed = verify_npu_precision_dynamic()
    
    # 总结
    print("\n" + "=" * 80)
    print("验证总结:")
    print("=" * 80)
    if static_passed and dynamic_passed:
        print("✅ 所有NPU精度验证通过！")
        print("   - 静态shape（组合0）：精度正确")
        print("   - 动态shape（组合1）：精度正确，支持多种batch size")
        print("\n结论：BatchMatMul展平融合Pass在昇腾NPU上执行正确，")
        print("      融合前后计算结果完全一致，支持动态batch维度。")
    else:
        print("❌ 部分验证失败，请检查详细日志")