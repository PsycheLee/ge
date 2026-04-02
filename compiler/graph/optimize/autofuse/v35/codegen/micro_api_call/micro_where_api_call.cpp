/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "micro_where_api_call.h"
#include "micro_api_call_factory.h"
#include "ascir_ops.h"
#include <sstream>

namespace codegen {
Status MicroWhereApiCall::Init(const ascir::NodeView &node) {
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

std::string MicroWhereApiCall::GetDtypeName(const TensorManager &tensor_mng) {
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

void MicroWhereApiCall::GenerateIntermediateTensors(const TensorManager &tensor_mng, const TPipe &tpipe,
                                                      CallParam &param, const std::string &dtype_name,
                                                      std::vector<std::string> &intermediate_tensor_names,
                                                      std::stringstream &ss) {
  size_t scalar_count = 0;
  for (size_t i = 0; i < input_scalar_.size(); ++i) {
    if (input_scalar_[i] && i != 0) {
      std::string intermediate_name = "scalar_tmp_" + std::to_string(scalar_count);
      intermediate_tensor_names.push_back(intermediate_name);

      // 定义中间RegTensor
      ss << "  AscendC::MicroAPI::RegTensor<" << dtype_name << "> " << intermediate_name << ";" << std::endl;

      // 生成Duplicate调用
      auto &scalar_arg = this->inputs_[i];
      ss << "  AscendC::MicroAPI::Duplicate(" << intermediate_name << ", ";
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

void MicroWhereApiCall::GenerateNonMaskInputs(const TensorManager &tensor_mng, const TPipe &tpipe,
                                                 const std::vector<std::string> &intermediate_tensor_names,
                                                 std::stringstream &ss) {
  // 处理非mask的输入
  for (size_t i = 0; i < this->inputs_.size(); ++i) {
    auto &in_arg = this->inputs_[i];
    auto tensor = tensor_mng.GetTensor(in_arg.second);
    GE_CHK_BOOL_EXEC(tensor != nullptr, return, "tensor is nullptr");
    if (tensor->init_as_mask_reg_ == false) {
      if (input_scalar_[i] && i != 0) {
        // 使用中间tensor代替scalar输入
        ss << intermediate_tensor_names[i] << ", ";
      } else {
        if (in_arg.first == TensorType::REG_TENSOR) {
          auto reg_tensor = tensor_mng.GetTensor(in_arg.second);
          GE_CHK_BOOL_EXEC(reg_tensor != nullptr, return, "reg_tensor is nullptr");
          ss << *reg_tensor << ", ";
        } else {
          auto pipe_tensor = tpipe.GetTensor(in_arg.second);
          GE_CHK_BOOL_EXEC(pipe_tensor != nullptr, return, "pipe_tensor is nullptr");
          ss << *pipe_tensor << ", ";
        }
      }
    }
  }
}

void MicroWhereApiCall::GenerateMaskInputs(const TensorManager &tensor_mng, const TPipe &tpipe,
                                             const std::vector<std::string> &intermediate_tensor_names,
                                             std::stringstream &ss) {
  (void)tpipe;
  // 处理mask的输入
  bool first = true;
  for (size_t i = 0; i < this->inputs_.size(); ++i) {
    auto &in_arg = this->inputs_[i];
    auto tensor = tensor_mng.GetTensor(in_arg.second);
    GE_CHK_BOOL_EXEC(tensor != nullptr, return, "tensor is nullptr");
    if (tensor->init_as_mask_reg_ == true) {
      if (!first) {
        ss << ", ";
      }
      first = false;
      if (input_scalar_[i] && i != 0) {
        // 使用中间tensor代替scalar输入
        ss << intermediate_tensor_names[i];
      } else {
        auto mask_tensor = tensor_mng.GetTensor(in_arg.second);
        GE_CHK_BOOL_EXEC(mask_tensor != nullptr, return, "mask_tensor is nullptr");
        ss << *mask_tensor;
      }
    }
  }
}

Status MicroWhereApiCall::Generate(const codegen::TensorManager &tensor_mng, const TPipe &tpipe,
                                   CallParam &param, std::string &result) {
  std::stringstream ss;

  // 获取输出tensor的数据类型，用于创建中间tensor
  std::string dtype_name = GetDtypeName(tensor_mng);

  // 针对每个scalar输入（除第1个外），创建中间tensor并生成Duplicate调用
  std::vector<std::string> intermediate_tensor_names;
  GenerateIntermediateTensors(tensor_mng, tpipe, param, dtype_name, intermediate_tensor_names, ss);

  // 生成原始算子调用
  ss << "  AscendC::MicroAPI::" << this->api_name_ << "(";
  for (auto out_arg : this->outputs_) {
    auto tensor = tensor_mng.GetTensor(out_arg.second);
    GE_CHK_BOOL_EXEC(tensor != nullptr, return ge::FAILED, "tensor is nullptr");
    ss << *tensor << ", ";
  }

  GenerateNonMaskInputs(tensor_mng, tpipe, intermediate_tensor_names, ss);
  GenerateMaskInputs(tensor_mng, tpipe, intermediate_tensor_names, ss);

  ss << ");" << std::endl;
  result = ss.str();
  return ge::SUCCESS;
}

static MicroApiCallRegister<MicroWhereApiCall> register_micro_where_api_call("MicroWhereApiCall");
}  // namespace codegen
