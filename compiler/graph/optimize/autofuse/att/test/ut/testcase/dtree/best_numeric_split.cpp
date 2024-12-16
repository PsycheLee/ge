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
#include "mse_gain.h"
#include "best_numeric_split.h"

namespace att {
class BestNumericSplitTest : public ::testing::Test {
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

TEST(BestNumericSplitTest, SplitIfBetterNormal) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  MatData<double> labels(3, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  labels(1, 0) = 3;
  labels(1, 1) = 4;
  labels(2, 0) = 5;
  labels(2, 1) = 6;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 1;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num, mini_gain_split,
                                                           split_info, gain_function, false);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, SplitIfBetterNotEnoughNodes) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0};
  MatData<double> labels(1, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 2;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num, mini_gain_split,
                                                           split_info, gain_function, false);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, SplitIfBetterSameLabels) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  MatData<double> labels(3, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  labels(1, 0) = 3;
  labels(1, 1) = 4;
  labels(2, 0) = 5;
  labels(2, 1) = 6;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 1;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num, mini_gain_split,
                                                           split_info, gain_function, false);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, SplitIfBetterBinaryNormal) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  MatData<double> labels(3, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  labels(1, 0) = 3;
  labels(1, 1) = 4;
  labels(2, 0) = 5;
  labels(2, 1) = 6;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 1;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num,
                                                           mini_gain_split, split_info, gain_function);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, SplitIfBetterBinaryNotEnoughNodes) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0};
  MatData<double> labels(1, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 2;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num,
                                                           mini_gain_split, split_info, gain_function);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, SplitIfBetterBinarySameLabels) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  MatData<double> labels(3, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  labels(1, 0) = 3;
  labels(1, 1) = 4;
  labels(2, 0) = 5;
  labels(2, 1) = 6;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 1;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num,
                                                           mini_gain_split, split_info, gain_function);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, ChildrenNumNormal) {
  std::vector<double> split_info = {1.0};
  size_t result = BestNumericSplit<MSEGain>::ChildrenNum(split_info);
  EXPECT_EQ(result, 2U);
}

TEST(BestNumericSplitTest, ChildrenNumEmpty) {
  std::vector<double> split_info;
  size_t result = BestNumericSplit<MSEGain>::ChildrenNum(split_info);
  EXPECT_EQ(result, 0U);
}

TEST(BestNumericSplitTest, CalculateDirectionNormal) {
  std::vector<double> split_info = {2.5};
  size_t result1 = BestNumericSplit<MSEGain>::CalculateDirection(2.0, split_info);
  EXPECT_EQ(result1, 0U);

  size_t result2 = BestNumericSplit<MSEGain>::CalculateDirection(3.0, split_info);
  EXPECT_EQ(result2, 1U);
}

TEST(BestNumericSplitTest, CalculateDirectionEmpty) {
  std::vector<double> split_info;
  size_t result = BestNumericSplit<MSEGain>::CalculateDirection(2.0, split_info);
  EXPECT_EQ(result, SIZE_MAX);
}

TEST(BestNumericSplitTest, SplitIfBetterBinaryNotEnoughData) {
  MSEGain gain_function;
  std::vector<double> data = {};
  MatData<double> labels(1, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 2;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num,
                                                           mini_gain_split, split_info, gain_function);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST(BestNumericSplitTest, SplitIfBetterBinaryNormalLowPerf) {
  MSEGain gain_function;
  std::vector<double> data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
  MatData<double> labels(3, 2);
  labels(0, 0) = 1;
  labels(0, 1) = 2;
  labels(1, 0) = 3;
  labels(1, 1) = 4;
  labels(2, 0) = 5;
  labels(2, 1) = 6;
  std::vector<double> split_info;
  double best_gain = 0.0;
  size_t mini_leaf_num = 1;
  double mini_gain_split = 0.0;

  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num,
                                                           mini_gain_split, split_info, gain_function, false);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}
}  // namespace att