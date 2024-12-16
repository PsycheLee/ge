/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */
#include <iostream>
#include "gtest/gtest.h"
#define private public
#include "mse_gain.h"

namespace att {
class MSEGainTest : public ::testing::Test {
 public:
  static void TearDownTestCase() {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase() {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {}
  void TearDown() override {}
};

TEST(MSEGainTest, EvaluateNormal) {
  std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};
  double result = MSEGain::Evaluate(values);
  EXPECT_NEAR(result, -2.0, 1e-9);
}

TEST(MSEGainTest, EvaluateInvalidRange) {
  std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};
  double result = MSEGain::Evaluate(values, 3, 2);
  EXPECT_DOUBLE_EQ(result, 0.0);
}

TEST(MSEGainTest, EvaluateOutOfRange) {
  std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};
  double result = MSEGain::Evaluate(values, 0, 10);
  EXPECT_DOUBLE_EQ(result, 0.0);
}

TEST(MSEGainTest, OutputLeafValueNormal) {
  std::vector<double> labels = {1.0, 2.0, 3.0, 4.0, 5.0};
  MSEGain mse_gain;
  double result = mse_gain.OutputLeafValue(labels);
  EXPECT_NEAR(result, 3.0, 1e-9);
}

TEST(MSEGainTest, BinaryGainsNormal) {
  MSEGain mse_gain;
  mse_gain.BinaryScanInitialize<double>({1.0, 2.0, 3.0, 4.0, 5.0}, 3);
  auto result = mse_gain.BinaryGains();
  EXPECT_NEAR(std::get<0>(result), -0.25, 1e-6);
  EXPECT_NEAR(std::get<1>(result), -0.66666666666666785, 1e-6);
}

TEST(MSEGainTest, BinaryScanInitializeNormal) {
  MSEGain mse_gain;
  mse_gain.BinaryScanInitialize<double>({1.0, 2.0, 3.0, 4.0, 5.0}, 3);
  EXPECT_NEAR(mse_gain.left_mean_, 1.5, 1e-6);
  EXPECT_NEAR(mse_gain.right_mean_, 4.0, 1e-6);
}

TEST(MSEGainTest, BinaryStepNormal) {
  MSEGain mse_gain;
  mse_gain.BinaryScanInitialize<double>({1.0, 2.0, 3.0, 4.0, 5.0}, 3);
  mse_gain.BinaryStep<double>({1.0, 2.0, 3.0, 4.0, 5.0}, 2);
  EXPECT_NEAR(mse_gain.left_mean_, 2.0, 1e-6);
  EXPECT_NEAR(mse_gain.right_mean_, 4.5, 1e-6);
}

TEST(MSEGainTest, BeginGreaterThanEnd) {
  std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};
  size_t begin = 3;
  size_t end = 2;
  EXPECT_EQ(MSEGain::Evaluate(values, begin, end), 0.0);
}

TEST(MSEGainTest, EndOutOfBounds) {
  std::vector<double> values = {1.0, 2.0, 3.0, 4.0, 5.0};
  size_t begin = 2;
  size_t end = 6;
  EXPECT_EQ(MSEGain::Evaluate(values, begin, end), 0.0);
}

TEST(MSEGainTest, EmptyVector) {
  std::vector<double> values = {};
  EXPECT_EQ(MSEGain::Evaluate(values), 0.0);
}

TEST(MSEGainTest, SumBeginGreaterThanEnd) {
  std::vector<int> values = {1, 2, 3, 4, 5};
  double sum = 100.0;  // 初始值不为0，用于验证是否被修改
  MSEGain::Sum(values, 3, 2, sum);
  EXPECT_DOUBLE_EQ(sum, 100.0);
}
}  // namespace att