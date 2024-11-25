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

#ifndef DTREE_MSE_GAIN_H_
#define DTREE_MSE_GAIN_H_
#include "log.h"
#include "base_types.h"
#include "error_code.h"

namespace att {
// MSE（均方误差）增益, 最大化该量以最大化增益（减小集合的方差）
class MSEGain {
 public:
  MSEGain() = default;

  MSEGain(const MSEGain &) = delete;

  MSEGain &operator=(const MSEGain &) = delete;

  virtual ~MSEGain() = default;

  template <typename T>
  static double Evaluate(const std::vector<T> &values, const size_t begin, const size_t end) {
    if (begin > end) {
      ATTLOGE(PARAM_INVALID, "begin = %zu > end = %zu.", begin, end);
      return 0.0;
    }
    if (end > values.size()) {
      ATTLOGE(PARAM_INVALID, "invalid end = %zu, value size = %zu.", end, values.size());
      return 0.0;
    }
    double mean = 0.0;
    Sum(values, begin, end, mean);
    mean /= (double)(end - begin);

    std::vector<double> sub_values(values.begin() + begin, values.begin() + end);
    // 计算每个元素与均值的差的平方
    std::vector<double> squared_errors;
    squared_errors.reserve(sub_values.size());
    for (double value : sub_values) {
      squared_errors.push_back(std::pow(value - mean, 2)); // 这里计算每个值与均值的差的平方
    }

    // 计算平方误差的累加和
    double mse = 0.0;
    for (double squared_error : squared_errors) {
      mse += squared_error;
    }
    mse /= (double)(end - begin);
    return -mse;
  }

  /**
   * 评估给定数组的值
   *
   * @param values 包含要评估的数值的数组
   * @return 评估结果
   */
  template <typename T>
  static double Evaluate(const std::vector<T> &values) {
    if (values.size() == 0U) {
      return 0.0;
    }

    return Evaluate(values, 0U, values.size());
  }

  /**
   * 计算叶子节点的值
   *
   * @param labels 包含标签值的数组
   * @return 叶子节点的值
   */
  template <typename T>
  double OutputLeafValue(const std::vector<T> &labels) {
    double sum;
    Sum(labels, 0, labels.size(), sum);
    return sum / labels.size();
  }

  /**
   * 计算当前节点左右树的均方误差（MSE）
   *
   * @return 包含左右树MSE的元组
   */
  std::tuple<double, double> BinaryGains() {
    double mse_left = left_sum_squares_ / left_size_ - left_mean_ * left_mean_;
    double mse_right = (total_sum_squares_ - left_sum_squares_) / right_size_ - right_mean_ * right_mean_;

    return std::make_tuple(-mse_left, -mse_right);
  }

  /**
   * 缓存前缀平方和，以便高效计算增益值
   *
   * @param labels 包含标签值的数组
   * @param minimum 最小索引值
   */
  template <typename T>
  void BinaryScanInitialize(const std::vector<T> &labels, const size_t minimum) {
    left_mean_ = 0.0;
    right_mean_ = 0.0;
    left_size_ = 0.0;
    right_size_ = 0.0;
    left_sum_squares_ = 0.0;
    total_sum_squares_ = 0.0;

    std::vector<double> squared_errors;
    squared_errors.reserve(labels.size());
    for (double value : labels) {
      squared_errors.push_back(std::pow(value, 2)); // 计算每个值的平方
    }

    for (double squared_error : squared_errors) {
      total_sum_squares_ += squared_error;
    }

    for (size_t i = 0U; i < minimum - 1U; ++i) {
      const double x = labels[i];
      ++left_size_;
      left_mean_ += x;
      left_sum_squares_ += x * x;
    }
    if (left_size_ > 1e-9) {
      left_mean_ /= left_size_;
    }

    for (size_t i = minimum - 1U; i < labels.size(); ++i) {
      const double x = labels[i];
      ++right_size_;
      right_mean_ += x;
    }
    if (right_size_ > 1e-9) {
      right_mean_ /= right_size_;
    }
  }

  /**
   * 执行二进制扫描的单步操作
   *
   * @param labels 包含标签值的数组
   * @param index 当前处理的索引
   */
  template <typename T>
  void BinaryStep(const std::vector<T> &labels, const size_t index) {
    // index有效值调用者会保证
    const double x = labels[index];

    // 更新左子集的平方和
    left_sum_squares_ += x * x;
    // 更新左子集的均值
    left_mean_ = (left_mean_ * left_size_ + x) / (left_size_ + 1);
    ++left_size_;
    // 更新右子集的均值
    right_mean_ = (right_mean_ * right_size_ - x) / (right_size_ - 1);
    --right_size_;
  }

 private:
  /**
   * 计算给定范围内数组元素的和(一种高性能实现)
   *
   * @param values 包含要计算的数值的数组
   * @param begin 计算范围的起始索引
   * @param end 计算范围的结束索引（不包括）
   * @param sum 存储计算结果的变量
   */
  template <typename T>
  static inline void Sum(const std::vector<T> &values, const size_t begin, const size_t end, double &sum) {
    // 初始化四个临时变量用于存储部分和
    double total[4] = {0.0, 0.0, 0.0, 0.0};
    if (begin > end) {
      sum = 0.0;
      ATTLOGE(PARAM_INVALID, "begin = %zu > end = %zu.", begin, end);
      return;
    }
    // 指令矢量化的优化，每次处理四个元素，以提高计算效率
    for (size_t i = begin + 3U; i < end; i += 4U) {
      total[0] += values[i - 3U];
      total[1] += values[i - 2U];
      total[2] += values[i - 1U];
      total[3] += values[i];
    }

    // 尾块处理
    if ((end - begin) % 4U == 1U) {
      total[0] += values[end - 1U];
    } else if ((end - begin) % 4U == 2U) {
      total[0] += values[end - 2U];
      total[1] += values[end - 1U];
    } else if ((end - begin) % 4U == 3U) {
      total[0] += values[end - 3U];
      total[1] += values[end - 2U];
      total[2] += values[end - 1U];
    }
    total[0] += total[1] + total[2] + total[3];
    sum = total[0];
  }

 private:
  double left_sum_squares_;
  double left_size_;
  double right_size_;
  double left_mean_;
  double right_mean_;
  double total_sum_squares_;
};
}  // namespace att
#endif