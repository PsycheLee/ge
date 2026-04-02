/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "micro_div_api_call.h"
#include "micro_api_call_factory.h"
#include "ascir_ops.h"
#include <sstream>

namespace codegen {
Status MicroDivApiCall::Init(const ascir::NodeView &node) {
  auto in_data_nodes = node->GetInDataNodes();
  input_scalar_.resize(in_data_nodes.size(), false);
  for (size_t i = 0; i < in_data_nodes.size(); ++i) {
    if (in_data_nodes.at(i)->GetType() == "Scalar") {
      input_scalar_[i] = true;
    }
    GELOGI("name:%s, input[%zu] scalar:%d", node->GetNamePtr(), i, input_scalar_[i]);
  }
  return ge::SUCCESS;
}

std::string MicroDivApiCall::GetDtypeName(const TensorManager &tensor_mng) {
  std::string dtype_name;
  if (!this->outputs_.empty()) {
    auto out_tensor_id = this->outputs_[0].second;
    const auto *out_tensor = tensor_mng.GetTensor(out_tensor_id);
    GE_CHK_BOOL_EXEC(out_tensor != nullptr, return dtype_name, "out_tensor is nullptr");
    auto ret = Tensor::DtypeName(out_tensor->dtype_, dtype_name);
    GE_CHK_BOOL_EXEC(ret == ge::SUCCESS, return dtype_name, "Get dtype name failed for scalar broadcast tensor");
  }
  return dtype_name;
}

void MicroDivApiCall::GenerateIntermediateTensors(const TensorManager &tensor_mng, const TPipe &tpipe,
                                                     CallParam &param, const std::string &dtype_name,
                                                     std::vector<std::string> &intermediate_tensor_names,
                                                     std::stringstream &ss) {
  size_t scalar_count = 0;
  for (size_t i = 0; i < input_scalar_.size(); ++i) {
    if (input_scalar_[i]) {
      std::string intermediate_name = "scalar_tmp_" + std::to_string(scalar_count);
      intermediate_tensor_names.push_back(intermediate_name);

      // 定义中间RegTensor
      ss << "AscendC::MicroAPI::RegTensor<" << dtype_name << "> " << intermediate_name << ";" << std::endl;

      // 生成Duplicate调用
      auto &scalar_arg = this->inputs_[i];
      ss << "AscendC::MicroAPI::Duplicate(" << intermediate_name << ", ";
      if (scalar_arg.first == TensorType::REG_TENSOR) {
        auto tensor = tensor_mng.GetTensor(scalar_arg.second);
        GE_CHK_BOOL_EXEC(tensor != nullptr, return, "tensor is nullptr");
        ss << *tensor;
      } else {
        auto tensor = tpipe.GetTensor(scalar_arg.second);
        GE_CHK_BOOL_EXEC(tensor != nullptr, return, "tensor is nullptr");
        ss << *tensor;
      }
      ss << ", " << param.p_reg << ");" << std::endl;

      scalar_count++;
    } else {
      intermediate_tensor_names.push_back("");
    }
  }
}

void MicroDivApiCall::GenerateOriginalApiCall(const TensorManager &tensor_mng, const TPipe &tpipe,
                                                 CallParam &param,
                                                 const std::vector<std::string> &intermediate_tensor_names,
                                                 const std::string &input_dtype_name, ge::DataType input_dtype,
                                                 std::stringstream &ss) {
  (void)tpipe;
  // 生成原始算子调用
  ss << "AscendC::MicroAPI::" << this->api_name_;
  if (input_dtype == ge::DT_FLOAT) {
    ss << "<" << input_dtype_name << ", &high_precision_div_mode" << ">";
  }
  ss << "(";
  for (const auto &out_arg : this->outputs_) {
    auto tensor = tensor_mng.GetTensor(out_arg.second);
    GE_CHK_BOOL_EXEC(tensor != nullptr, return, "tensor is nullptr");
    ss << *tensor << ", ";
  }
  for (size_t i = 0; i < this->inputs_.size(); ++i) {
    auto &in_arg = this->inputs_[i];
    if (input_scalar_[i]) {
      // 使用中间tensor代替scalar输入
      ss << intermediate_tensor_names[i] << ", ";
    } else {
      auto tensor = tensor_mng.GetTensor(in_arg.second);
      GE_CHK_BOOL_EXEC(tensor != nullptr, return, "tensor is nullptr");
      ss << *tensor << ", ";
    }
  }
  ss << param.p_reg << ");" << std::endl;
}

Status MicroDivApiCall::Generate(const codegen::TensorManager &tensor_mng, const TPipe &tpipe,
                                 CallParam &param, std::string &result) {
  std::stringstream ss;

  auto input_tensor_id = GetInputTensorIdByIndex(0);
  auto input_tensor0 = tensor_mng.GetTensor(input_tensor_id);
  GE_CHK_BOOL_EXEC(input_tensor0 != nullptr, return ge::FAILED, "input tensor is null, id: %d", input_tensor_id);

  auto input_dtype = input_tensor0->dtype_;

  std::string input_dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(input_dtype, input_dtype_name), "Get data type:%d failed",
                    static_cast<int32_t>(input_dtype));

  // 获取输出tensor的数据类型，用于创建中间tensor
  std::string dtype_name = GetDtypeName(tensor_mng);

  // 针对每个scalar输入，创建中间tensor并生成Duplicate调用
  std::vector<std::string> intermediate_tensor_names;
  GenerateIntermediateTensors(tensor_mng, tpipe, param, dtype_name, intermediate_tensor_names, ss);

  // 生成原始算子调用
  GenerateOriginalApiCall(tensor_mng, tpipe, param, intermediate_tensor_names, input_dtype_name, input_dtype, ss);

  result = ss.str();
  return ge::SUCCESS;
}

static MicroApiCallRegister<MicroDivApiCall> register_micro_div_api_call("MicroDivApiCall");
}  // namespace codegen
