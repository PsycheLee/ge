/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "buf_occupy_expr.h"
#include "arg_list_manager.h"
#include "api_perf_register/ascendc_api_perf.h"

namespace att {
constexpr char kKernelInitBuffer[] = "KERNEL_INIT_BUFFER";
constexpr int32_t kKernelInitBufferSize = 8 * 1024;
constexpr int32_t kDefaultUBAlignSize = 32;
const std::unordered_map<HardwareDef, std::string> kScope2Str = {
    {HardwareDef::L1, "L1"},   {HardwareDef::UB, "UB"},
    {HardwareDef::L0A, "L0A"}, {HardwareDef::L0B, "L0B"},
    {HardwareDef::L0C, "L0C"}, {HardwareDef::BTBUF, "BTBUF"},
    {HardwareDef::GM, "GM"},   {HardwareDef::HARDWAREERR, "INVALID"}};

void BufOccupyExpr::SummaryBufferOccup(std::unordered_map<HardwareDef, Expr> &current_occup, const HardwareDef scope,
                                       Expr &new_occup) {
  if (current_occup.find(scope) == current_occup.end()) {
    current_occup[scope] = new_occup;
  } else {
    auto &a = current_occup[scope];
    current_occup[scope] = ge::expression::Add(a, new_occup);
  }
}

Status BufOccupyExpr::GetCoTensorSizeExpr(const std::vector<std::vector<TensorPtr>> &co_tensors, Expr &expr) {
  for (const auto &tensors : co_tensors) {
    Expr total_size;
    for (const auto &tensor : tensors) {
      Expr tensor_size_expr = ArgListManager::GetInstance().GetArgExpr(tensor->name);
      ATT_CHECK_NOTNULL(tensor_size_expr, "Tensor [%s] has no expr.", tensor->name.c_str());
      if (total_size != nullptr) {
        total_size = ge::expression::Add(total_size, tensor_size_expr);
      } else {
        total_size = tensor_size_expr;
      }
    }
    if (expr == nullptr) {
      expr = total_size;
    } else {
      expr = ge::expression::Max(expr, total_size);
    }
  }
  return SUCCESS;
}

Status BufOccupyExpr::GetOccupInContainer(ContainerPtr &container, Expr &container_occup_expr) {
  std::set<TensorPtr> co_tensors;  // 收集所用有同存节点的tensor
  for (const auto &tensors : container->GetCoTensors()) {
    for (const auto &tensor : tensors) {
      co_tensors.insert(tensor);
    }
  }
  // 获取共存tensor size total
  ATT_CHK_STATUS_RET(GetCoTensorSizeExpr(container->GetCoTensors(), container_occup_expr), "Get tensor size failed.");
  for (const auto &tensor : container->allocated_tensors) {
    if (co_tensors.find(tensor) != co_tensors.end()) {
      continue;
    }
    // 对于单个container内的占用，取max
    Expr tensor_size_expr = ArgListManager::GetInstance().GetArgExpr(tensor->name);
    ATT_CHECK_NOTNULL(tensor_size_expr, "Tensor [%s] has no expr.", tensor->name.c_str());
    if (container_occup_expr != nullptr) {
      container_occup_expr = ge::expression::Max(container_occup_expr, tensor_size_expr);
    } else {
      container_occup_expr = tensor_size_expr;
    }
  }
  // 最大tensor_size * buffer_num
  Expr buffer_num_expr = ArgListManager::GetInstance().GetArgExpr(container->name);
  if (buffer_num_expr != nullptr) {
    container_occup_expr = ge::expression::Mul(container_occup_expr, buffer_num_expr);
  }
  ATT_CHECK_NOTNULL(container_occup_expr, "Container [%s] has no expr.", container->name.c_str());
  ATTLOGD("Get container [%s] occupy : [%s]", container->name.c_str(), container_occup_expr->Str().c_str());
  if ((container->align != nullptr) && !(container->align->Eq(CreateExpr(1)))) {
    container_occup_expr = Mul(Ceiling(Div(container_occup_expr, container->align)), container->align);
  }
  return SUCCESS;
}

Status BufOccupyExpr::GetBufferOccupInContainer(std::unordered_map<HardwareDef, Expr> &buffer_occup,
                                                std::map<std::string, Expr> &container_exprs) {
  for (auto &container : tuning_space_->containers) {
    Expr container_occup_expr;
    ATT_CHK_STATUS_RET(GetOccupInContainer(container, container_occup_expr), "Get container occupy failed.");
    container_exprs[container->name] = container_occup_expr;
    for (const auto &scope : container->buf_location) {
      SummaryBufferOccup(buffer_occup, scope, container_occup_expr);
      ATT_CHECK_NOTNULL(buffer_occup[scope], "Get scope [%d] occupy faild.", static_cast<int32_t>(scope));
      ATTLOGD("Get scope [%d] occupy : [%s]", static_cast<int32_t>(scope), buffer_occup[scope]->Str().c_str());
    }
  }
  auto init_buffer_expr = CreateExpr(kKernelInitBufferSize + kDefaultUBAlignSize);
  container_exprs[kKernelInitBuffer] = init_buffer_expr;
  SummaryBufferOccup(buffer_occup, HardwareDef::UB, init_buffer_expr);
  ATTLOGD("Add init buffer 8KB+32B(default ub aligned size) occupy for UB");
  return SUCCESS;
}

Status BufOccupyExpr::GetTotalGlobalOccup(Expr &global_occup_expr) {
  Expr container_occup_expr;
  for (auto &container : tuning_space_->global_containers) {
    ATT_CHK_STATUS_RET(GetOccupInContainer(container, container_occup_expr), "Get container occupy failed.");
    ATTLOGD("Get container [%s] occupy : [%s]", container->name.c_str(), container_occup_expr->Str().c_str());
    if (global_occup_expr != nullptr) {
      global_occup_expr = Add(global_occup_expr, container_occup_expr);
    } else {
      global_occup_expr = container_occup_expr;
    }
  }
  return SUCCESS;
}

Status BufOccupyExpr::GetTotalBufferOccup(std::unordered_map<HardwareDef, Expr> &buffer_occup,
                                          std::map<std::string, Expr> &container_exprs) {
  // 获取queue的buffer占用
  GetBufferOccupInContainer(buffer_occup, container_exprs);
  for (auto &bufferOccupItem : buffer_occup) {
    auto scopeIter = kScope2Str.find(bufferOccupItem.first);
    if (scopeIter == kScope2Str.end()) {
      continue;
    }
    ArgListManager::GetInstance().SetArgExpr(scopeIter->second, bufferOccupItem.second);
  }
  return SUCCESS;
}

}  // namespace att
