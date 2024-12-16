#include <iostream>
#include <fstream>
#include "gtest/gtest.h"
#include "dtree.h"
#include "test_func.h"

using namespace att;
class TestDtree : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
  }

  void TearDown() override {
  }
};

TEST_F(TestDtree, test_dtree_int) {
  auto ret = std::system("cp -r ../test/st/testcase/dtree/*.csv ./ -f");
  EXPECT_EQ(ret, 0);
  MatData<int> train_data;
  MatData<int>::ParseCSV("request.csv", train_data);
  MatData<int> train_responses;
  MatData<int>::ParseCSV("labels.csv", train_responses);

  DecisionTreeRegressor tree("test_func");

  const double mse = tree.Train(train_data, train_responses);
  std::cout << "MSE of trained tree is " << mse << "." << std::endl;

  std::vector<int> row_data;
  auto idx = 200; // 测试数据索引
  train_data.Row(idx, row_data);
  const int prediction = tree.Predict(row_data);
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

  std::vector<int> test_predictions;
  tree.Predict(train_data, test_predictions);

  double test_average_error = 0.0;
  std::vector<int> col_data;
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
  const int func_prediction = test_func(row_data);
  std::cout << "Predicted value for func prediction test point is "
            << func_prediction << ", dtree value " << prediction << ", origin value "
            << train_responses(idx, 0) << "." << std::endl;

  ASSERT_EQ(func_prediction, prediction);
  ASSERT_LE(test_average_error, 0.5);
  std::stringstream output;
  std::vector<std::string> features;
  for (size_t i = 0; i < train_data.GetCols(); i++) {
    features.push_back("cols_" + std::to_string(i));
  }

  tree.SerializeToFile<int>(tree, features, "test_func_int.h");
}

TEST_F(TestDtree, test_dtree_double) {
  auto ret = std::system("cp -r ../test/st/testcase/dtree/*.csv ./ -f");
  MatData<double> train_data;
  MatData<double>::ParseCSV("fa_request.csv", train_data);
  MatData<double> train_responses;
  MatData<double>::ParseCSV("fa_labels.csv", train_responses);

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

  tree.SerializeToFile<int>(tree, features, "test_func.h");
  ASSERT_LE(test_average_error, -1e-18);
}

TEST_F(TestDtree, SplitIfBetterNormal) {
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
  labels.PrintMat();
  labels.PrintMatToFile("test.csv");
  double result = BestNumericSplit<MSEGain>::SplitIfBetter(best_gain, data, labels, mini_leaf_num, mini_gain_split,
                                                           split_info, gain_function, false);
  EXPECT_EQ(result, DBL_MAX);
  EXPECT_EQ(split_info.size(), 0U);
}

TEST_F(TestDtree, BinaryGainsNormal) {
  MSEGain mse_gain;
  mse_gain.BinaryScanInitialize<double>({1.0, 2.0, 3.0, 4.0, 5.0}, 3);
  auto result = mse_gain.BinaryGains();
  EXPECT_NEAR(std::get<0>(result), -0.25, 1e-6);
  EXPECT_NEAR(std::get<1>(result), -0.66666666666666785, 1e-6);
}

TEST_F(TestDtree, NormalCase) {
  std::string input = "  a, b , c , d  ";
  std::vector<std::string> expected = {"a", "b", "c", "d"};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

TEST_F(TestDtree, EmptyString) {
  std::string input = "";
  std::vector<std::string> expected = {};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

TEST_F(TestDtree, NoDelimiter) {
  std::string input = "  a b c d  ";
  std::vector<std::string> expected = {"a b c d"};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

TEST_F(TestDtree, ConstructorMemoryAllocationFailure) {
  // 模拟内存分配失败
  EXPECT_THROW(MatData<int> mat(1000000000, 1000000000), std::invalid_argument);
}

TEST_F(TestDtree, CopyConstructorInvalidMatData) {
  MatData<int> mat;
  EXPECT_THROW(MatData<int> mat_copy(mat), std::invalid_argument);
}

TEST_F(TestDtree, AssignmentOperatorSelfAssignment) {
  MatData<int> mat(2, 2);
  mat = mat;
  // 自赋值不应抛出异常
  EXPECT_NO_THROW(mat = mat);
}

TEST_F(TestDtree, AssignmentOperatorInvalidMatData) {
  MatData<int> mat;
  MatData<int> mat_copy(2, 2);
  EXPECT_THROW(mat_copy = mat, std::invalid_argument);
}

TEST_F(TestDtree, MoveConstructor) {
  MatData<int> mat(2, 2);
  MatData<int> mat_move(std::move(mat));
  EXPECT_EQ(mat.GetRows(), 0);
  EXPECT_EQ(mat.GetCols(), 0);
  EXPECT_EQ(mat_move.GetRows(), 2);
  EXPECT_EQ(mat_move.GetCols(), 2);
}

TEST_F(TestDtree, MoveAssignmentOperatorSelfAssignment) {
  MatData<int> mat(2, 2);
  mat = std::move(mat);
  // 自移动赋值不应抛出异常
  EXPECT_NO_THROW(mat = std::move(mat));
}

TEST_F(TestDtree, IndexOperatorOutOfBounds) {
  MatData<int> mat(2, 2);
  EXPECT_THROW(mat(2, 2), std::invalid_argument);
  EXPECT_THROW(mat(3, 1), std::invalid_argument);
  EXPECT_THROW(mat(1, 3), std::invalid_argument);
}

TEST_F(TestDtree, SwapRowsInvalidIndices) {
  MatData<int> mat(2, 2);
  EXPECT_EQ(mat.SwapRows(2, 1), FAILED);
  EXPECT_EQ(mat.SwapRows(1, 2), FAILED);
  EXPECT_EQ(mat.SwapRows(2, 2), FAILED);
}

TEST_F(TestDtree, RowsInvalidIndices) {
  MatData<int> mat(2, 2);
  MatData<int> row_mat;
  EXPECT_EQ(mat.Rows(2, 1, row_mat), FAILED);
}

TEST_F(TestDtree, ColInvalidIndices) {
  MatData<int> mat(2, 2);
  std::vector<int> col_data;
  EXPECT_EQ(mat.Col(2, col_data), FAILED);
}

TEST_F(TestDtree, RowInvalidIndices) {
  MatData<int> mat(2, 2);
  std::vector<int> row_data;
  EXPECT_EQ(mat.Row(2, row_data), FAILED);
}
