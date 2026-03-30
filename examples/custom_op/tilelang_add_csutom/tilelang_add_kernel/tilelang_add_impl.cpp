/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <acl/acl.h>
#include <aclnnop/aclnn_add.h>
#include <c10/core/DeviceType.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>


// 辅助函数：将 PyTorch 数据类型转换为 ACL 数据类型
aclDataType convertTorchDtypeToAcl(c10::ScalarType dtype) {
    switch (dtype) {
        case c10::ScalarType::Float: return ACL_FLOAT;
        case c10::ScalarType::Half: return ACL_FLOAT16;
        case c10::ScalarType::Int: return ACL_INT32;
        case c10::ScalarType::Long: return ACL_INT64;
        case c10::ScalarType::Double: return ACL_DOUBLE;
        case c10::ScalarType::Char: return ACL_INT8;
        case c10::ScalarType::Byte: return ACL_UINT8;
        default: 
            TORCH_CHECK(false, "Unsupported dtype: ", dtype);
            return ACL_DT_UNDEFINED;
    }
}
// 辅助函数：将 at::Tensor 转换为 aclTensor
aclTensor* torchTensorToAclTensor(const at::Tensor& tensor) {
    // 确保张量在 NPU 上
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                "Tensor must be on NPU device, got: ", tensor.device());
    
    // 确保张量连续
    at::Tensor contig_tensor = tensor.contiguous();
    
    // 获取形状
    auto sizes = contig_tensor.sizes();
    std::vector<int64_t> dims(sizes.begin(), sizes.end());
    
    // 获取数据类型
    aclDataType acl_dtype = convertTorchDtypeToAcl(contig_tensor.scalar_type());
    
    // 获取数据指针
    void* data_ptr = contig_tensor.data_ptr();
    
    // 创建 aclTensor
    aclTensor* acl_tensor = aclCreateTensor(
        dims.data(),           // shape 数组
        dims.size(),           // 维度数
        acl_dtype,             // 数据类型
        nullptr,               // stride (nullptr 表示连续内存)
        0,                     // stride 数量
        ACL_FORMAT_ND,         // 数据格式
        dims.data(),           // 原始 shape 数组
        dims.size(),           // 原始维度数
        data_ptr               // 设备内存指针
    );
    
    TORCH_CHECK(acl_tensor != nullptr, "Failed to create aclTensor");
    return acl_tensor;
}

// 辅助函数：释放 aclTensor
void destroyAclTensor(aclTensor* tensor) {
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
}

// 辅助函数：创建 alpha 标量
template<typename T>
aclScalar* createAlphaScalar(T alpha_value, aclDataType dtype) {
    void* alpha_ptr = malloc(sizeof(T));
    memcpy(alpha_ptr, &alpha_value, sizeof(T));
    aclScalar* alpha = aclCreateScalar(alpha_ptr, dtype);
    free(alpha_ptr);
    return alpha;
}

// 核心算子实现：使用 aclnnAdd（支持 alpha 缩放）
at::Tensor add_stub_impl(const at::Tensor& x, const at::Tensor& y) {
    double alpha = 1.0;
    // 1. 检查输入
    TORCH_CHECK(x.device() == y.device(), "x and y must be on same device");
    TORCH_CHECK(x.sizes() == y.sizes(), "x and y must have same shape");
    TORCH_CHECK(x.dtype() == y.dtype(), "x and y must have same dtype");
    
    // 2. 创建输出 tensor（预分配内存）
    auto out = at::empty_like(x);
    
    // 3. 获取当前 NPU Stream（PyTorch 管理的 Stream）
    auto stream = c10_npu::getCurrentNPUStream();
    aclrtStream acl_stream = stream.stream();
    
    // 4. 转换为 aclTensor
    aclTensor* acl_x = torchTensorToAclTensor(x);
    aclTensor* acl_y = torchTensorToAclTensor(y);
    aclTensor* acl_out = torchTensorToAclTensor(out);
    
    // 5. 创建 alpha 标量
    aclDataType acl_dtype = convertTorchDtypeToAcl(x.scalar_type());
    aclScalar* alpha_scalar = nullptr;
    
    // 根据数据类型创建对应的 alpha 标量
    if (x.scalar_type() == c10::ScalarType::Float) {
        float alpha_val = static_cast<float>(alpha);
        alpha_scalar = createAlphaScalar<float>(alpha_val, acl_dtype);
    } else if (x.scalar_type() == c10::ScalarType::Half) {
        // 对于 float16，alpha 也需要是 float16
        // 注意：C++ 中没有原生 float16 类型，需要特殊处理
        // 这里简化处理，实际可能需要使用 half 库
        float alpha_val = static_cast<float>(alpha);
        alpha_scalar = createAlphaScalar<float>(alpha_val, ACL_FLOAT16);
    } else if (x.scalar_type() == c10::ScalarType::Double) {
        double alpha_val = alpha;
        alpha_scalar = createAlphaScalar<double>(alpha_val, acl_dtype);
    } else if (x.scalar_type() == c10::ScalarType::Int) {
        int alpha_val = static_cast<int>(alpha);
        alpha_scalar = createAlphaScalar<int>(alpha_val, acl_dtype);
    } else {
        TORCH_CHECK(false, "Unsupported dtype for alpha: ", x.scalar_type());
    }
    
    // 6. 两段式调用 aclnnAdd（包含 alpha 参数）
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    
    // 🔑 关键：aclnnAddGetWorkspaceSize 的完整签名
    // aclnnAddGetWorkspaceSize(aclTensor *self, aclTensor *other, 
    //                           aclScalar *alpha, aclTensor *out,
    //                           uint64_t *workspaceSize, aclOpExecutor **executor)
    aclnnStatus ret = aclnnAddGetWorkspaceSize(
        acl_x,           // self
        acl_y,           // other  
        alpha_scalar,    // alpha 缩放系数 ✅
        acl_out,         // out
        &workspace_size, 
        &executor
    );
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnAddGetWorkspaceSize failed: ", ret);
    
    // 分配 workspace 内存
    void* workspace = nullptr;
    if (workspace_size > 0) {
        ret = aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
        TORCH_CHECK(ret == ACL_SUCCESS, "aclrtMalloc failed for workspace: ", ret);
    }
    
    // 第二段：执行异步加法
    ret = aclnnAdd(workspace, workspace_size, executor, acl_stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnAdd execution failed: ", ret);
    ACL_APP_LOG(ACL_INFO, "***************************** enter aclnnAdd stream %p", acl_stream);
    
    // 7. 清理资源
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    destroyAclTensor(acl_x);
    destroyAclTensor(acl_y);
    destroyAclTensor(acl_out);
    if (alpha_scalar != nullptr) {
        aclDestroyScalar(alpha_scalar);
    }    
    return out;
}

// 核心算子实现：使用 aclnnAdd（支持 alpha 缩放）
at::Tensor& add_stub_out_impl(const at::Tensor& x, const at::Tensor& y, at::Tensor& out) {
    double alpha = 1.0;
    // 1. 检查输入
    TORCH_CHECK(x.device() == y.device(), "x and y must be on same device");
    TORCH_CHECK(x.sizes() == y.sizes(), "x and y must have same shape");
    TORCH_CHECK(x.dtype() == y.dtype(), "x and y must have same dtype");
    
    // 2. 创建输出 tensor（预分配内存）
    //auto out = at::empty_like(x);
    
    // 3. 获取当前 NPU Stream（PyTorch 管理的 Stream）
    auto stream = c10_npu::getCurrentNPUStream();
    aclrtStream acl_stream = stream.stream();
    
    // 4. 转换为 aclTensor
    aclTensor* acl_x = torchTensorToAclTensor(x);
    aclTensor* acl_y = torchTensorToAclTensor(y);
    aclTensor* acl_out = torchTensorToAclTensor(out);
    
    // 5. 创建 alpha 标量
    aclDataType acl_dtype = convertTorchDtypeToAcl(x.scalar_type());
    aclScalar* alpha_scalar = nullptr;
    
    // 根据数据类型创建对应的 alpha 标量
    if (x.scalar_type() == c10::ScalarType::Float) {
        float alpha_val = static_cast<float>(alpha);
        alpha_scalar = createAlphaScalar<float>(alpha_val, acl_dtype);
    } else if (x.scalar_type() == c10::ScalarType::Half) {
        // 对于 float16，alpha 也需要是 float16
        // 注意：C++ 中没有原生 float16 类型，需要特殊处理
        // 这里简化处理，实际可能需要使用 half 库
        float alpha_val = static_cast<float>(alpha);
        alpha_scalar = createAlphaScalar<float>(alpha_val, ACL_FLOAT16);
    } else if (x.scalar_type() == c10::ScalarType::Double) {
        double alpha_val = alpha;
        alpha_scalar = createAlphaScalar<double>(alpha_val, acl_dtype);
    } else if (x.scalar_type() == c10::ScalarType::Int) {
        int alpha_val = static_cast<int>(alpha);
        alpha_scalar = createAlphaScalar<int>(alpha_val, acl_dtype);
    } else {
        TORCH_CHECK(false, "Unsupported dtype for alpha: ", x.scalar_type());
    }
    
    // 6. 两段式调用 aclnnAdd（包含 alpha 参数）
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    
    // 🔑 关键：aclnnAddGetWorkspaceSize 的完整签名
    // aclnnAddGetWorkspaceSize(aclTensor *self, aclTensor *other, 
    //                           aclScalar *alpha, aclTensor *out,
    //                           uint64_t *workspaceSize, aclOpExecutor **executor)
    aclnnStatus ret = aclnnAddGetWorkspaceSize(
        acl_x,           // self
        acl_y,           // other  
        alpha_scalar,    // alpha 缩放系数 ✅
        acl_out,         // out
        &workspace_size, 
        &executor
    );
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnAddGetWorkspaceSize failed: ", ret);
    
    // 分配 workspace 内存
    void* workspace = nullptr;
    if (workspace_size > 0) {
        ret = aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
        TORCH_CHECK(ret == ACL_SUCCESS, "aclrtMalloc failed for workspace: ", ret);
    }
    
    // 第二段：执行异步加法
    ret = aclnnAdd(workspace, workspace_size, executor, acl_stream);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclnnAdd execution failed: ", ret);
    ACL_APP_LOG(ACL_INFO, "***************************** enter aclnnAdd stream %p", acl_stream);
    
    // 7. 清理资源
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    destroyAclTensor(acl_x);
    destroyAclTensor(acl_y);
    destroyAclTensor(acl_out);
    if (alpha_scalar != nullptr) {
        aclDestroyScalar(alpha_scalar);
    }    
    return out;
}

// 以下是提供的注册到torch的交付件 
namespace tilelang_op {
at::Tensor tilelang_add_npu_impl(const at::Tensor& x, const at::Tensor& y) {
    // 提供impl实现
    return add_stub_impl(x, y);
    // return x;
}

at::Tensor& tilelang_add_out_impl(const at::Tensor& x, const at::Tensor& y, at::Tensor& z) {
    // 提供impl实现
    return add_stub_out_impl(x, y, z);
    // return z;
}
}  // namespace tilelang_op


// 定义算子 schema
TORCH_LIBRARY(tilelang_op, m) {
    m.def("tilelang_add(Tensor x, Tensor y) -> Tensor");

    // out 版本 - 支持零拷贝输出
    m.def("tilelang_add.out(Tensor x, Tensor y, *, Tensor(a!) out) -> Tensor(a!)");
}

// PrivateUse1 key：供 Python eager 模式 NPU tensor 调用
TORCH_LIBRARY_IMPL(tilelang_op, PrivateUse1, m) {
    m.impl("tilelang_add", TORCH_FN(tilelang_op::tilelang_add_npu_impl));
    m.impl("tilelang_add.out", TORCH_FN(tilelang_op::tilelang_add_out_impl));
}

// Meta key：torchair / torch.compile 图模式形状推导
TORCH_LIBRARY_IMPL(tilelang_op, Meta, m) {
    m.impl("tilelang_add", [](const at::Tensor& x, const at::Tensor& y) -> at::Tensor {
        return at::empty_like(x);
    });
    m.impl("tilelang_add.out", [](const at::Tensor& x, const at::Tensor& y, at::Tensor& out) -> at::Tensor& {
        return out;
    });
}

