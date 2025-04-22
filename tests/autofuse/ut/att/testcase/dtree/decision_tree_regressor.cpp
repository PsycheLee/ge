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
#define private public
#include "decision_tree_regressor.h"
#include "dtree.h"

namespace att {
class DecisionTreeRegressorTest : public ::testing::Test {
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

TEST(DecisionTreeRegressorTest, ChildNormal) {
  DecisionTreeRegressor tree;
  tree.children_.push_back(new DecisionTreeRegressor());
  tree.children_.push_back(new DecisionTreeRegressor());

  EXPECT_NO_THROW(tree.Child(0));
  EXPECT_NO_THROW(tree.Child(1));
}

TEST(DecisionTreeRegressorTest, ChildException) {
  DecisionTreeRegressor tree;
  EXPECT_THROW(tree.Child(0), std::invalid_argument);
  EXPECT_THROW(tree.Child(1), std::invalid_argument);
}

// 测试 Serialize 函数
TEST(DecisionTreeRegressorTest, SerializeNormal) {
  DecisionTreeRegressor tree;
  std::vector<std::string> features = {"feature1", "feature2"};
  std::string expected =
      "\tif (feature_vector[0] <= 0.000000) {\n\t\treturn 0.000000;\n\t}\n\telse {\n\t\treturn 0.000000;\n\t}\n";

  tree.split_feature_ = 0;
  tree.split_info_ = {0.0};
  tree.children_.push_back(new DecisionTreeRegressor());
  tree.children_.push_back(new DecisionTreeRegressor());

  std::string result = DecisionTreeRegressor::Serialize(tree, features);
  EXPECT_EQ(result, expected);
}

TEST(DecisionTreeRegressorTest, SerializeNull) {
  DecisionTreeRegressor tree;
  std::vector<std::string> features = {"feature1", "feature2"};
  EXPECT_EQ(DecisionTreeRegressor::Serialize(tree, features), "\treturn 0.000000;\n");
}

// 测试 SerializeToFile 函数
TEST(DecisionTreeRegressorTest, SerializeToFileNormal) {
  DecisionTreeRegressor tree;
  std::vector<std::string> features = {"feature1", "feature2"};
  std::string file = "test_output.cpp";

  tree.split_feature_ = 0;
  tree.split_info_ = {0.0};
  tree.children_.push_back(new DecisionTreeRegressor());
  tree.children_.push_back(new DecisionTreeRegressor());

  EXPECT_EQ(DecisionTreeRegressor::SerializeToFile<double>(tree, features, file), ge::SUCCESS);
}

TEST(DecisionTreeRegressorTest, SerializeToFileException) {
  DecisionTreeRegressor tree;
  std::vector<std::string> features = {"feature1", "feature2"};
  std::string invalid_file = "/invalid/path/test_output.cpp";

  EXPECT_EQ(DecisionTreeRegressor::SerializeToFile<double>(tree, features, invalid_file), ge::FAILED);
}

// 测试 CalculateChoiceDirection 函数
TEST(DecisionTreeRegressorTest, CalculateChoiceDirectionNormal) {
  DecisionTreeRegressor tree;
  tree.split_feature_ = 0;
  tree.split_info_ = {0.0};

  std::vector<double> point = {0.5, 1.0};
  EXPECT_EQ(tree.CalculateChoiceDirection(point), 1);
}

TEST(TrainTest, DataLabelsMismatch) {
  DecisionTreeRegressor tree;
  MatData<double> data(10, 5);   // 假设数据是10行5列
  MatData<double> labels(5, 1);  // 假设标签是5行1列
  EXPECT_EQ(tree.Train(data, labels), 0.0);
}

TEST(TrainTest, MiniLeafNumZero) {
  DecisionTreeRegressor tree;
  MatData<double> data(10, 5);    // 假设数据是10行5列
  MatData<double> labels(10, 1);  // 假设标签是10行1列
  EXPECT_EQ(tree.Train(data, labels, 0U), 0.0);
}

TEST(TrainTest, MaxDepthZero) {
  DecisionTreeRegressor tree;
  MatData<double> data(10, 5);    // 假设数据是10行5列
  MatData<double> labels(10, 1);  // 假设标签是10行1列
  EXPECT_EQ(tree.Train(data, labels, 1U, 1e-6, 0U), 0.0);
}

TEST(DecisionTreeRegressorTest, CalculateChoiceDirectionException) {
  DecisionTreeRegressor tree;
  std::vector<double> point = {0.5, 1.0};
  EXPECT_EQ(tree.CalculateChoiceDirection(point), SIZE_MAX);
}

TEST(DecisionTreeRegressorTest, TrainNormal) {
  DecisionTreeRegressor tree;
  MatData<double> data(2, 2);
  MatData<double> labels(2, 1);
  MSEGain gain_function;

  data(0, 0) = 1.0;
  data(0, 1) = 2.0;
  data(1, 0) = 3.0;
  data(1, 1) = 4.0;
  labels(0, 0) = 1.0;
  labels(1, 0) = 2.0;
  tree.mini_gain_split_ = 0.0;
  tree.mini_leaf_num_ = 1;
  EXPECT_NO_THROW(tree.Train(data, 0, 2, labels, 1, gain_function));
}

TEST(DecisionTreeRegressorTest, TrainException) {
  DecisionTreeRegressor tree;
  MatData<double> data(2, 2);
  MatData<double> labels(2, 1);
  MSEGain gain_function;
  tree.mini_gain_split_ = 0.0;
  tree.mini_leaf_num_ = 1;

  EXPECT_EQ(tree.Train(data, 0, 2, labels, 1, gain_function), 0.0);
}

TEST(DecisionTreeRegressorTest, TrainExceptionScenarios) {
  DecisionTreeRegressor tree;
  MatData<double> data(10, 5);
  MatData<double> labels(10, 1);
  MSEGain gain_function;
  tree.mini_gain_split_ = 0.0;
  tree.mini_leaf_num_ = 1;


  // 测试子节点数量不等于预期数量
  tree.children_.resize(3);  // 假设 kChildNum = 2
  EXPECT_EQ(tree.Train(data, 0, 10, labels, 2, gain_function), 0.0);

  // 测试 data.Rows 失败
  MatData<double> badData(0, 0);
  EXPECT_EQ(tree.Train(badData, 0, 10, labels, 2, gain_function), 0.0);

  // 测试 rows.Col 失败
  MatData<double> badColData(10, 0);
  EXPECT_EQ(tree.Train(badColData, 0, 10, labels, 2, gain_function), 0.0);

  // 测试 labels.Rows 失败
  MatData<double> badLabels(0, 0);
  EXPECT_EQ(tree.Train(data, 0, 10, badLabels, 2, gain_function), 0.0);
}

TEST(DecisionTreeRegressorTest, test_dtree_double) {
  auto ret = std::system(std::string("cp -r ").append(UT_DIR).append("/testcase/dtree/*.csv ./ -f").c_str());
  MatData<double> train_data;
  MatData<double>::ParseCSV("request.csv", train_data);
  MatData<double> train_responses;
  MatData<double>::ParseCSV("labels.csv", train_responses);

  DecisionTreeRegressor tree("test_func");

  const double mse = tree.Train(train_data, train_responses);
  std::cout << "MSE of trained tree is " << mse << "." << std::endl;

  std::vector<double> row_data;
  auto idx = 200; // 测试数据索引
  train_data.Row(idx, row_data);
  const double prediction = tree.Predict(row_data);
  std::cout << " * The root node has " << tree.ChildrenNum() << " children."
            << std::endl;
  std::cout << " * The tree has " << tree.LeavesNum() << " leaves."
            << std::endl;
  if (tree.ChildrenNum() > 0) {
    for (size_t i = 0; i < tree.ChildrenNum(); ++i) {
      std::cout << " * Child " << i << " of the root has "
                << tree.Child(i).LeavesNum() << " leaves in its subtree."
                << std::endl;
    }
  }

  std::vector<double> test_predictions;
  tree.Predict(train_data, test_predictions);

  double test_average_error = 0.0;
  std::vector<double> col_data;
  train_responses.Col(0, col_data);
  CalculateMean(col_data, test_predictions, test_average_error);
  auto same = 0;
  for (size_t i = 0; i < test_predictions.size(); ++i) {
    if ((uint32_t)(test_predictions[i]) == (uint32_t)(col_data[i])) {
      same++;
    }
  }
  for (size_t i = 0; i < test_predictions.size(); ++i) {
    std::cout << " * Prediction for test point " << i << " is "
              << test_predictions[i] << ",  "
              << col_data[i] << "." << std::endl;
  }
  std::cout << "Average error on test set: " << test_average_error << "."
            << std::endl;

  std::cout << "total name: " << test_predictions.size() << " same num: ."
            << same << std::endl;
  ASSERT_GT(row_data.size(), 0);
  std::vector<std::string> features;
  for (size_t i = 0; i < train_data.GetCols(); i++) {
    features.push_back("cols_" + std::to_string(i));
  }

  tree.SerializeToFile<int>(tree, features, "ut_test_func.h");
  ASSERT_LE(test_average_error, 4e-16);
}
}  // namespace att