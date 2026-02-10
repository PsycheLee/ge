/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <fstream>
#include "graph/custom_op.h"
#include "acl/acl_rt.h"
#include "aicpu_kernel_context.h"

using namespace ge;

// AscendC Kernel Eager模式直调实现
class AddCustom : public EagerExecuteOp {
public:
  graphStatus Execute(gert::EagerOpExecutionContext *ctx) override {
    // 1. 获取输入/输出张量
    const gert::Tensor *input_x = ctx->GetInputTensor(0);
    const gert::Tensor *input_y = ctx->GetInputTensor(1);
    gert::Tensor *output_z = ctx->GetOutputTensor(0);

    // 2. 校验张量属性
    if (input_x->GetDataType() != DT_FLOAT || input_y->GetDataType() != DT_FLOAT) {
      std::cerr << "Only support float32 dtype!" << std::endl;
      return GRAPH_FAILED;
    }
    if (input_x->GetShapeSize() != input_y->GetShapeSize()) {
      std::cerr << "Input shapes must be same!" << std::endl;
      return GRAPH_FAILED;
    }

    // 3. 获取算子属性（元素总数）
    int64_t n_elements = input_x->GetShapeSize();

    // 4. 构造AICPU Kernel上下文
    aicpu::KernelContext ctx_aicpu;
    ctx_aicpu.SetInput("x", input_x->GetAddr(), input_x->GetSize());
    ctx_aicpu.SetInput("y", input_y->GetAddr(), input_y->GetSize());
    ctx_aicpu.SetOutput("z", output_z->GetAddr(), output_z->GetSize());
    ctx_aicpu.SetAttr("n_elements", n_elements);

    // 5. 调用AscendC Kernel（Eager直调）
    auto kernel = aicpu::OpDefRegistry::GetKernel("AddCustom");
    if (kernel == nullptr) {
      std::cerr << "AscendC Kernel 'AddCustom' not found!" << std::endl;
      return GRAPH_FAILED;
    }

    int32_t ret = kernel->Compute(ctx_aicpu);
    if (ret != 0) {
      std::cerr << "AscendC Kernel execute failed, ret=" << ret << std::endl;
      return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
  }
};

// GE算子注册（关联AscendC Kernel）
REG_AUTO_MAPPING_OP(AddCustom);
