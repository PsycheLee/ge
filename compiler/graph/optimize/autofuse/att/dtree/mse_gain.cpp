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

#include "mse_gain.h"

namespace att {
std::tuple<double, double> MSEGain::BinaryGains() const {
  double mse_left = left_sum_squares_ / left_size_ - left_mean_ * left_mean_;
  double mse_right = (total_sum_squares_ - left_sum_squares_) / right_size_ - right_mean_ * right_mean_;
  return std::make_tuple(-mse_left, -mse_right);
}
}  // namespace att