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

#ifndef DTREE_BEST_NUMERIC_SPLIT_H_
#define DTREE_BEST_NUMERIC_SPLIT_H_
#include "log.h"
#include "base_types.h"
#include "error_code.h"
#include "mat_data.h"

inline bool IsEqual(double a, double b)
{
  const double epsilon = 1e-9;
  double abs = (a > b) ? (a - b) : (b - a);
  return abs < epsilon;
}

namespace att {
static const size_t kChildNum = 2U;
constexpr float kDivisorForMidpoint = 2.0;
template <typename GainFunction>
class BestNumericSplit {
 public:
  BestNumericSplit() = default;

  BestNumericSplit(const BestNumericSplit &) = delete;

  BestNumericSplit &operator=(const BestNumericSplit &) = delete;

  virtual ~BestNumericSplit() = default;

  // 找最优切分点
  template <typename T>
  static double SplitIfBetter(const double best_gain, const std::vector<T> &data, const MatData<T> &labels,
                              const size_t mini_leaf_num, const double mini_gain_split, std::vector<double> &split_info,
                              GainFunction &gain_function, bool high_perf = true) {
    // 没有足够的节点就不切分
    if (data.size() < (mini_leaf_num * kChildNum)) {
      return DBL_MAX;
    }
    // 都相同的label值
    if (IsEqual(best_gain, 0.0)) {
      return DBL_MAX;
    }

    // 对数据做排序
    std::vector<uint32_t> sorted_index = SortIndex(data);
    std::vector<double> sorted_resp(labels.GetNums());
    for (size_t i = 0U; i < sorted_resp.size(); ++i) {
      sorted_resp[i] = labels(sorted_index[i], 0U);
    }

    // 如果第一个元素与最后一个元素相同，我们就不能在这个维度上分裂，都一样了没有必要在分割
    if (IsEqual(data[sorted_index[0U]], data[sorted_index[sorted_index.size() - 1U]])) {
      return DBL_MAX;
    }

    double best_found_gain = std::min(best_gain + mini_gain_split, 0.0);
    bool improved = false;

    // 空叶子节点没有意义
    const size_t minimum = std::max(mini_leaf_num, (size_t)1U);
    best_found_gain *= data.size();
    if (high_perf) {
      gain_function.BinaryScanInitialize(sorted_resp, minimum);
    }

    // 查找所有可能得切分点，选出最优的
    for (size_t index = minimum; index < data.size() - minimum + 1U; ++index) {
      if (high_perf) {
        gain_function.BinaryStep(sorted_resp, index - 1U);
      }
      // 保证两个数据不相同
      if (IsEqual(data[sorted_index[index]], data[sorted_index[index - 1U]])) {
        continue;
      }

      // 计算左右节点的增益
      double left_gain;
      double right_gain;
      if (high_perf) {
        std::tuple<double, double> binary_gains = gain_function.BinaryGains();
        left_gain = std::get<0>(binary_gains);
        right_gain = std::get<1>(binary_gains);
      } else {
        left_gain = gain_function.Evaluate(sorted_resp, 0, index);
        right_gain = gain_function.Evaluate(sorted_resp, index, labels.GetNums());
      }

      // 计算当前分割点的增益。
      double gain = double(index) * left_gain + double(sorted_resp.size() - index) * right_gain;
      if (gain >= 0.0) {
        split_info.resize(1U);
        // 计算分割点的中间值
        split_info[0] = (data[sorted_index[index - 1U]] + data[sorted_index[index]]) / kDivisorForMidpoint;

        // 在一些非常极端的情况下，浮点不准确可能会导致分割结果成为上限，这对以后来说是有问题的，因为所有的子点都会被发送到左边的子节点。如果发生这种情况，需要逐步降低
        if (IsEqual(split_info[0], data[sorted_index[index]])) {
          split_info[0] = std::nexttoward(split_info[0], data[sorted_index[index - 1U]]);
        }
        return gain;
      }
      // 发现更好的切分
      if (gain > best_found_gain) {
        best_found_gain = gain;
        split_info.resize(1U);
        // 计算中间值，作为分割点
        split_info[0] = (data[sorted_index[index - 1U]] + data[sorted_index[index]]) / kDivisorForMidpoint;
        improved = true;

        if (IsEqual(split_info[0], data[sorted_index[index]])) {
          split_info[0] = std::nexttoward(split_info[0], data[sorted_index[index - 1U]]);
        }
      }
    }

    // 没有改进原样返回
    if (!improved) {
      return DBL_MAX;
    }

    best_found_gain /= data.size();
    return best_found_gain;
  }

  static size_t ChildrenNum(const std::vector<double> &split_info) {
    return split_info.size() == 0U ? 0U : kChildNum;
  }

  // 给一个值决策走左节点还是右节点
  template <typename T>
  static size_t CalculateDirection(const T &point, const std::vector<double> &split_info) {
    if (split_info.size() == 0U) {
      return SIZE_MAX;
    } else if (point <= split_info[0]) {
      return 0U;  // 左节点
    } else {
      return 1U;  // 右节点
    }
  }

 private:
  /**
   * 对一个double类型的向量进行排序，并返回排序后的索引
   *
   * @param vec 需要排序的double类型向量
   * @return 排序后的索引向量
   */
  template <typename T>
  static inline std::vector<uint32_t> SortIndex(const std::vector<T> &vec) {
    size_t size = vec.size();
    std::vector<uint32_t> index(size);
    for (size_t i = 0U; i < size; ++i) {
      index[i] = i;
    }
    // 按照值对索引进行排序
    std::sort(index.begin(), index.end(), [&vec](size_t a, size_t b) { return vec[a] < vec[b]; });

    return std::move(index);
  }
};
}  // namespace att
#endif