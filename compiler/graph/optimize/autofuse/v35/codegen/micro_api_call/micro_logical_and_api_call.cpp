/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "micro_api_call_factory.h"
#include "ascir_ops.h"

#include "micro_logical_and_api_call.h"

namespace codegen {
Status MicroLogicalAndApiCall::Generate(const codegen::TensorManager &tensor_mng, [[maybe_unused]] const TPipe &tpipe,
                                          CallParam &param, string &result) {
  GE_ASSERT_TRUE(this->inputs_.size() == 2, "LogicalAnd api call must have 2 inputs");
  GE_ASSERT_TRUE(this->outputs_.size() == 1, "LogicalAnd api call must have 1 output");

  std::stringstream ss;
  auto dtype = tensor_mng.GetTensor(this->inputs_[0].second)->dtype_;
  string dtype_name;
  Tensor::DtypeName(dtype, dtype_name);
  if (this->second_input_scalar_) {
    // 有scalar输入时：使用Compares(NE)和muls
    // 1. 声明一个临时寄存器变量保存compare结果
    ss << "AscendC::MicroAPI::RegTensor<" << dtype_name << "> tmp_compare_result;" << std::endl;

    // 2. 先比较第一个输入是否不等于0，结果保存到临时变量
    ss << "AscendC::MicroAPI::Compares<" << dtype_name << ", CMPMODE::NE>(";
    ss << "tmp_compare_result, ";
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(this->inputs_[0].second));
    ss << *(tensor_mng.GetTensor(this->inputs_[0].second)) << ", ";
    ss << "0, " << param.p_reg << ");" << std::endl;

    // 3. 然后将比较结果与scalar相乘
    ss << "AscendC::MicroAPI::muls(";
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(this->outputs_[0].second));
    ss << *(tensor_mng.GetTensor(this->outputs_[0].second)) << ", ";
    ss << "tmp_compare_result, ";
    GE_ASSERT_NOTNULL(tpipe.GetTensor(this->inputs_[1].second));
    ss << *(tpipe.GetTensor(inputs_[1].second));
    ss << ", " << param.p_reg << ");" << std::endl;
  } else {
    // 没有scalar输入时（两个都是tensor）：直接调用AscendC::MicroAPI::And
    ss << "AscendC::MicroAPI::" << this->api_name_ << "(";
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(this->outputs_[0].second));
    ss << *(tensor_mng.GetTensor(this->outputs_[0].second)) << ", ";
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(this->inputs_[0].second));
    ss << *(tensor_mng.GetTensor(this->inputs_[0].second)) << ", ";
    GE_ASSERT_NOTNULL(tensor_mng.GetTensor(this->inputs_[1].second));
    ss << *(tensor_mng.GetTensor(inputs_[1].second)) << ", ";
    ss << param.p_reg << ");" << std::endl;
  }

  result = ss.str();
  return ge::SUCCESS;
}

Status MicroLogicalAndApiCall::Init(const ascir::NodeView &node) {
  if (node->GetInDataNodes().at(1)->GetType() == "Scalar") {
    this->second_input_scalar_ = true;
  }
  GELOGI("name:%s, second input scalar:%d", node->GetNamePtr(), this->second_input_scalar_);
  return ge::SUCCESS;
}

static MicroApiCallRegister<MicroLogicalAndApiCall> register_micro_logical_and_api_call("MicroLogicalAndApiCall");
}  // namespace codegen
