/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/framework/common_shape_fns.h"

using namespace tensorflow;

// 注册TF自定义算子（名称需与GE注册的AddAscendC匹配）
REGISTER_OP("AddAscendC")
    .Input("x: T")                // 输入x（float类型）
    .Input("y: T")                // 输入y（float类型）
    .Output("z: T")               // 输出z（float类型）
    .Attr("T: {float}")           // 仅支持float类型
    .SetShapeFn(shape_inference::BroadcastBinaryOpShapeFn); // 形状推断

// TF CPU端占位实现（仅用于入图，实际运行在NPU）
class AddAscendCOp : public OpKernel {
public:
    explicit AddAscendCOp(OpKernelConstruction* context) : OpKernel(context) {}

    void Compute(OpKernelContext* context) override {
        // 禁止CPU运行，强制走NPU
        OP_REQUIRES(context, false,
            errors::Unimplemented("AddAscendCOp only supports NPU device!"));
    }
};

// 注册CPU Kernel（TF入图必需，实际运行由GE接管）
REGISTER_KERNEL_BUILDER(Name("AddAscendC").Device(DEVICE_CPU), AddAscendCOp);
