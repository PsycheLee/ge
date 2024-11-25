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

#ifndef DTREE_DTREE_H_
#define DTREE_DTREE_H_
#include "mat_data.h"
#include "decision_tree_regressor.h"

namespace att {
/**
 * @brief 计算两个向量的均值差
 *
 * 该函数计算两个向量 `vec1` 和 `vec2` 的均值差。均值差是指两个向量对应元素的差值的平均值。
 *
 * @tparam T 向量元素的类型，可以是任何数值类型（如 `int`、`float`、`double` 等）
 * @param vec1 第一个输入向量
 * @param vec2 第二个输入向量
 * @param result 输出参数，用于存储计算得到的均值差
 * @return Status 函数执行的状态，可能的返回值包括 `SUCCESS` 和 `FAILED`
 */
template <typename T>
Status CalculateMean(const std::vector<T> &vec1, const std::vector<T> &vec2, double &result) {
  // 校验两个向量长度是否一致
  if (vec1.size() != vec2.size()) {
    ATTLOGE(PARAM_INVALID, "vec1 size = %zu, vec2 size = %zu not same.", vec1.size(), vec2.size());
    return FAILED;
  }

  if (vec1.size() == 0U) {
    ATTLOGE(PARAM_INVALID, "input size can't be 0.");
    return FAILED;
  }

  double sum = 0.0;
  for (size_t i = 0U; i < vec1.size(); ++i) {
    sum += vec1[i] - vec2[i];
  }

  result = sum / vec1.size();
  return SUCCESS;
}
}  // namespace att
#endif