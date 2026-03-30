/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 目标2：GE 自定义算子 TilelangAdd，通过 libtorch Dispatcher 调用 tilelang_op::tilelang_add
 *
 * 执行流程（GE 图模式下）：
 *   1. GE Execute 获取 gert::Tensor（数据位于 NPU 设备）
 *   2. aclrtMemcpy(D2H) 将 NPU 数据搬至 host CPU 缓冲
 *   3. at_npu::native::from_blob 将 CPU 缓冲包装为 at::Tensor
 *   4. 通过 libtorch Dispatcher 调用 tilelang_op::tilelang_add（CPU dispatch key 自动匹配）
 *   5. aclrtMemcpy(H2D) 将计算结果写入 GE 输出 Tensor
 *
 * 调用链说明：
 *   cpu tensor 传入 op.call() -> Dispatcher 根据 tensor device 选 CPU key
 *   -> tilelang_op::tilelang_add_cpu -> tilelang_add_host（循环计算）
 */

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "register/op_def_registry.h"
#include "graph/tensor.h"
#include "graph/custom_op.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"
#include <aclnnop/aclnn_add.h>
#include <c10/core/DeviceType.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/aten/common/from_blob.h>

aclrtStream g_stream = nullptr;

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
    if (g_stream != nullptr) {
        acl_stream = g_stream;
    }
    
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

using namespace ge;

/**
 * 将 ge::DataType 映射为 at::ScalarType
 */
static at::ScalarType MapGeDtypeToTorch(DataType dtype) {
    switch (dtype) {
        case DT_FLOAT:   return at::kFloat;
        case DT_DOUBLE:  return at::kDouble;
        case DT_FLOAT16: return at::kHalf;
        case DT_BF16:    return at::kBFloat16;
        case DT_INT32:   return at::kInt;
        case DT_INT64:   return at::kLong;
        default:
            std::cerr << "[TilelangAdd] Unsupported dtype " << dtype << ", fallback to float32" << std::endl;
            return at::kFloat;
    }
}

class ScopedTimer {
public:
    ScopedTimer(const std::string& name) : m_name(name), m_start(std::chrono::high_resolution_clock::now()) {}
    
    ~ScopedTimer() {
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration<double, std::milli>(end - m_start).count();
        std::cout << "[TIMER] " << m_name << " took " << duration << " ms" << std::endl;
    }
    
    double elapsed_ms() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(now - m_start).count();
    }
    
private:
    std::string m_name;
    std::chrono::time_point<std::chrono::high_resolution_clock> m_start;
};

void TestCovertCost(const gert::Tensor *input_x, const gert::Tensor *input_y, const gert::Tensor *output_z) {
    ScopedTimer timer("converter");
    for (size_t i = 0; i < 1000; ++i) {
        std::vector<int64_t> sizes_x;
    for (size_t i = 0; i < input_x->GetShape().GetShape().GetDimNum(); i++) {
        sizes_x.push_back(input_x->GetShape().GetShape().GetDim(i));
    }

    std::vector<int64_t> sizes_y;
    for (size_t i = 0; i < input_y->GetShape().GetShape().GetDimNum(); i++) {
        sizes_y.push_back(input_y->GetShape().GetShape().GetDim(i));
    }

    std::vector<int64_t> sizes_z;
    for (size_t i = 0; i < output_z->GetShape().GetShape().GetDimNum(); i++) {
        sizes_z.push_back(output_z->GetShape().GetShape().GetDim(i));
    }

    at::ScalarType torch_dtype = MapGeDtypeToTorch(input_x->GetDataType());
    
    at::Tensor torch_x = at_npu::native::from_blob(const_cast<void*>(input_x->GetAddr()), sizes_x, torch::TensorOptions()
    .dtype(torch_dtype)
    .device(at::Device(at::kPrivateUse1, 0)));

    at::Tensor torch_y = at_npu::native::from_blob(const_cast<void*>(input_y->GetAddr()), sizes_y, torch::TensorOptions()
    .dtype(torch_dtype)
    .device(at::Device(at::kPrivateUse1, 0)));

    at::Tensor torch_out_z = at_npu::native::from_blob(const_cast<void*>(output_z->GetAddr()), sizes_z, torch::TensorOptions()
    .dtype(torch_dtype)
    .device(at::Device(at::kPrivateUse1, 0)));
    }
}

/**
 * TilelangAdd：GE 自定义加法算子
 *
 * 核心设计：通过 libtorch Dispatcher 调用已注册的 tilelang_op::tilelang_add（PrivateUse1 key），
 * 而不是直接调用函数，保持与 PyTorch 算子体系的一致性。
 *
 * tilelang_add_impl.cpp 注册了两个 key：
 *   - PrivateUse1  <- Python eager 模式 NPU tensor 匹配此 key
 */
class TilelangAdd : public EagerExecuteOp {
public:
    graphStatus Execute(gert::EagerOpExecutionContext *ctx) {
        g_stream = ctx->GetStream();
        const gert::Tensor *input_x = ctx->GetInputTensor(0);
        const gert::Tensor *input_y = ctx->GetInputTensor(1);
        if (input_x == nullptr || input_y == nullptr) {
            std::cerr << "[TilelangAdd] Input tensor is null!" << std::endl;
            return GRAPH_FAILED;
        }
        const gert::StorageShape &output_shape = input_x->GetShape();
        DataType data_type = input_x->GetDataType();
        const gert::StorageFormat &format = input_x->GetFormat();
        gert::Tensor *output_z = ctx->MallocOutputTensor(0, output_shape, format, data_type);
        if (output_z == nullptr) {
            std::cerr << "[TilelangAdd] Failed to malloc output tensor!" << std::endl;
            return GRAPH_FAILED;
        }

        TestCovertCost(input_x, input_y, output_z);

        // 获取形状和类型
        ACL_APP_LOG(ACL_INFO, "***************************** enter in custom impl start to convert");
        std::vector<int64_t> sizes;
        for (size_t i = 0; i < input_x->GetShape().GetShape().GetDimNum(); i++) {
            ACL_APP_LOG(ACL_INFO, "***************************** cur dim is %ld", input_x->GetShape().GetShape().GetDim(i));
            sizes.push_back(input_x->GetShape().GetShape().GetDim(i));
        }
        at::ScalarType torch_dtype = MapGeDtypeToTorch(input_x->GetDataType());
        const size_t tensor_bytes = input_x->GetSize();
        
        // at::Tensor torch_x = at_npu::native::from_blob(const_cast<void*>(input_x->GetAddr()), sizes, torch::TensorOptions()
        // .dtype(torch_dtype)
        // .device(at::Device(at::kPrivateUse1, 0)));

        at::Tensor torch_x = at_npu::native::from_blob(const_cast<void*>(input_x->GetAddr()), sizes, torch::TensorOptions()
        .dtype(torch_dtype)
        .device(at::Device(at::kPrivateUse1, 0)));

        at::Tensor torch_y = at_npu::native::from_blob(const_cast<void*>(input_y->GetAddr()), sizes, torch::TensorOptions()
        .dtype(torch_dtype)
        .device(at::Device(at::kPrivateUse1, 0)));

        at::Tensor torch_out_z = at_npu::native::from_blob(const_cast<void*>(output_z->GetAddr()), sizes, torch::TensorOptions()
        .dtype(torch_dtype)
        .device(at::Device(at::kPrivateUse1, 0)));
        ACL_APP_LOG(ACL_INFO, "***************************** enter in custom impl convert to at::tensor");



        // Step 1: 使用 Meta kernel 推导输出 shape
        // auto op = torch::Dispatcher::singleton().findOp("tilelang_op::tilelang_add");
        // TORCH_CHECK(op.has_value());
        
        // // 创建 meta tensor 用于推导（零成本）
        // std::vector<at::Tensor> meta_inputs;
        // meta_inputs.emplace_back(torch_x);
        // meta_inputs.emplace_back(torch_y);
        // for (const auto& inp : inputs) {
        //     meta_inputs.push_back(at::empty(inp.sizes(), 
        //                                     inp.options().device(at::kMeta)));
        // }
        
        // // 调用算子获取 meta 输出（只推导 shape）
        // auto meta_output = op->call(meta_inputs[0], meta_inputs[1]);
        // std::cout << "Output shape: " << meta_output.sizes() << std::endl;

        const char *no_fallback = std::getenv("TEST_NO_FALLBACK");
        if (no_fallback != nullptr) {
            add_stub_out_impl(torch_x, torch_y, torch_out_z);
            ACL_APP_LOG(ACL_INFO, "***************************** end to call no fallback");
        } else {
            // auto cur_stm = ctx->GetStream();
            // auto aten_stream = c10_npu::getCurrentNPUStream().stream();
            // ACL_APP_LOG(ACL_INFO, "***************************** cur stm %p, aten stm %p", cur_stm, aten_stream);

            static const auto tilelang_add_op =
            torch::Dispatcher::singleton()
                .findSchemaOrThrow("tilelang_op::tilelang_add", "out");
                //.typed<at::Tensor&(const at::Tensor&, const at::Tensor&, at::Tensor&)>();
            const torch::FunctionSchema& schema = tilelang_add_op.schema();
            ACL_APP_LOG(ACL_INFO, "***************************** thj find Schema %s", schema);
            std::cout << "thj find Schema: " << schema << std::endl;

            for (const auto& arg : schema.arguments()) {
                if (arg.type()->kind() == c10::TypeKind::OptionalType) {
                    std::cout << "thj find optional " << arg.name() << std::endl;
                } else {
                    std::cout << "thj find required " << arg.name() << std::endl;
                }
            }
            at::Tensor torch_z = tilelang_add_op.typed<at::Tensor&(const at::Tensor&, const at::Tensor&, at::Tensor&)>().call(torch_x, torch_y, torch_out_z);
            ACL_APP_LOG(ACL_INFO, "***************************** end to call fallback");
        }
        
        return GRAPH_SUCCESS;
    }
};

/**
 * 注册 GE 自定义算子
 */
REG_OP(TilelangAdd)
    .INPUT(x, "T")
    .INPUT(y, "T")
    .OUTPUT(z, "T")
    .DATATYPE(T, TensorType({DT_FLOAT, DT_DOUBLE, DT_FLOAT16, DT_BF16, DT_INT32, DT_INT64}))
    .OP_END_FACTORY_REG(TilelangAdd);

/**
 * 形状推导：输出与输入 x 形状相同
 */
graphStatus InferShapeForAdd(gert::InferShapeContext *context) {
    const auto *input_shape = context->GetInputShape(0);
    auto *output_shape = context->GetOutputShape(0);
    if (input_shape == nullptr || output_shape == nullptr) {
        return GRAPH_FAILED;
    }
    *output_shape = *input_shape;
    return GRAPH_SUCCESS;
}

IMPL_OP(TilelangAdd).InferShape(InferShapeForAdd);

REG_AUTO_MAPPING_OP(TilelangAdd);
