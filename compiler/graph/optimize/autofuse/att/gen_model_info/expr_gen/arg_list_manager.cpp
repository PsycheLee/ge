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
const int32_t kContainerSizeSearch = -1;
Status ArgListManager::LoadArgList(const TuningSpacePtr &tuning_space) {
  // 每次加载清除历史信息
  arg_list_map_.clear();
  // 添加轴size表达式
  for (const auto &sub_axis : tuning_space->sub_axes) {
    // 如果是常量特殊处理，后面统一expr处理
    if (sub_axis->value > kVarValue) {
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
    if (container->GetBufferNum() == kContainerSizeSearch) {
      ATT_CHK_STATUS_RET(SetArgExpr(container->name, Var(container->name)),
                        "Add axis[%s] expr failed.", container->name.c_str());
    } else {
      ATT_CHK_STATUS_RET(SetArgExpr(container->name, IntImm(container->GetBufferNum())),
                        "Add axis[%s] expr failed.", container->name.c_str());
    }
    ATT_CHK_STATUS_RET(SetTensorSizeExpr(container->allocated_tensors),
                       "Set [%s]'s tensor expr failed.", container->name.c_str());
  }
  return SUCCESS;
}

Status ArgListManager::SizeInfoExpr(Expr &expr, const SizeInfo &size_info) {
  expr = size_info.GetSize();
  ATT_CHECK_NOTNULL(expr, "Update expr failed.");
  return SUCCESS;
}

Status ArgListManager::SetTensorSizeExpr(const std::vector<TensorPtr> &allocated_tensors) {
  for (const auto &tensor : allocated_tensors) {
    // 这里校验tensor的axis repeat stride的size是不是大小一致
    auto axis_size = tensor->dim_info.size();
    auto axis_repeats = tensor->repeat.size();
    auto axis_strides = tensor->stride.size();
    if ((axis_size!= axis_repeats) || (axis_size!= axis_strides)) {
      ATTLOGE(FAILED, "Tensor[%s]'s axis size is not equal to repeats or strides.", tensor->name.c_str());
    }
    Expr tensor_occu_expr = IntImm(1U);
    ATT_CHECK_NOTNULL(tensor_occu_expr, "Create expr failed.");
    for (size_t i = 0u; i < axis_size; ++i) {
      Expr stride_expr = tensor->stride[i].GetSize();
      Expr cur_size = Sub(Mul(tensor->repeat[i].GetSize(), stride_expr), stride_expr);
      tensor_occu_expr = Add(tensor_occu_expr, cur_size);
    }
    tensor_occu_expr = tensor_occu_expr->Simplify();
    ATT_CHECK_NOTNULL(tensor_occu_expr, "Create expr failed.");
    Expr typeSizeExpr = att::IntImm(tensor->data_type_size);
    tensor_occu_expr = Mul(tensor_occu_expr, typeSizeExpr);
    ATT_CHECK_NOTNULL(tensor_occu_expr, "Create expr failed.");
    ATT_CHK_STATUS_RET(SetArgExpr(tensor->name, tensor_occu_expr),
                       "Add tensor[%s] expr failed.", tensor->name.c_str());
    ATTLOGD("Get tensor[%s] size [%s].", tensor->name.c_str(), tensor_occu_expr->Str().c_str());
  }
  return SUCCESS;
}
}  // namespace att