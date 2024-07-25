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

#include "arg_list_manager.h"

namespace att {
const int32_t CONTAINER_SIZE_SEARCH = -1;
Status ArgListManager::LoadArgList(const TuningSpacePtr &tuning_space) {
  // 每次加载清除历史信息
  arg_list_map_.clear();
  // 添加轴size表达式
  for (const auto &sub_axis : tuning_space->sub_axes) {
    // 如果是常量特殊处理，后面统一expr处理
    if (sub_axis->value > -1) {
      SizeInfo const_size;
      const_size.value = sub_axis->value;
      ATT_CHK_STATUS_RET(AddArgExpr(sub_axis->name, const_size),
                        "Add axis[%s] expr failed.", sub_axis->name.c_str());
    }
    ATT_CHK_STATUS_RET(AddArgExpr(sub_axis->name, sub_axis->repeat),
                      "Add axis[%s] expr failed.", sub_axis->name.c_str());
  }
  // 添加queue、buf buffer num表达式
  for (const auto &container : tuning_space->containers) {
    if (container->GetBufferNum() == CONTAINER_SIZE_SEARCH) {
      ATT_CHK_STATUS_RET(SetArgExpr(container->name, StringImm(container->name)),
                        "Add axis[%s] expr failed.", container->name.c_str());
    } else {
      ATT_CHK_STATUS_RET(SetArgExpr(container->name, IntImm(BITNUM::BIT_32, container->GetBufferNum())),
                        "Add axis[%s] expr failed.", container->name.c_str());
    }
    ATT_CHK_STATUS_RET(SetTensorSizeExpr(container->allocated_tensors),
                       "Set [%s]'s tensor expr failed.", container->name.c_str());
  }
  return SUCCESS;
}

Status ArgListManager::SizeInfoExpr(Expr &expr, const SizeInfo &size_info) {
  Expr cur_var;
  for (auto &num : size_info.nums) {
    cur_var = GetArgExpr(num);
    ATT_CHECK_NOTNULL(cur_var, "Varible [%s] is not collected.", num);
    expr = UpdateExpr(expr, cur_var, OP_MUL);
    ATT_CHECK_NOTNULL(expr, "Update expr failed.");
  }
  for (auto &den : size_info.dens) {
    cur_var = GetArgExpr(den);
    ATT_CHECK_NOTNULL(cur_var, "Varible [%s] is not collected.", den);
    expr = UpdateExpr(expr, cur_var, OP_DIV);
    ATT_CHECK_NOTNULL(expr, "Update expr failed.");
  }
  return SUCCESS;
}

Status ArgListManager::SetTensorSizeExpr(const std::vector<TensorPtr> &allocated_tensors) {
  for (const auto &tensor : allocated_tensors) {
    Expr tensor_occu_expr;
    size_t num = tensor->repeat.size();
    ATTLOGD("Tensor description: [%s].", tensor->ToString().c_str());
    for (size_t i = 0U; i < num; i++) {
      Expr cur_var = UIntImm(BIT_32, 1U);
      ATT_CHECK_NOTNULL(cur_var, "Create expr failed.");
      ATT_CHK_STATUS_RET(SizeInfoExpr(cur_var, tensor->repeat[i]),
                         "Generate expression failed.");
      tensor_occu_expr = UpdateExpr(tensor_occu_expr, cur_var, OP_MUL);
    }
    Expr typeSizeExpr = att::IntImm(att::BITNUM::BIT_32, tensor->data_type_size);
    tensor_occu_expr = UpdateExpr(tensor_occu_expr, typeSizeExpr, OP_MUL);
    ATT_CHECK_NOTNULL(tensor_occu_expr, "Create expr failed.");
    ATT_CHK_STATUS_RET(SetArgExpr(tensor->name, tensor_occu_expr),
                       "Add tensor[%s] expr failed.", tensor->name.c_str());
    ATTLOGD("Get tensor[%s] size [%s].", tensor->name.c_str(), tensor_occu_expr->ToString().c_str());
  }
  return SUCCESS;
}
}  // namespace att