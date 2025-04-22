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
#include "mat_data.h"

namespace att {
class MatDataTest : public ::testing::Test {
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

TEST(MatDataTest, ConstructorMemoryAllocationFailure) {
  // 模拟内存分配失败
  EXPECT_THROW(MatData<int> mat(1000000000, 1000000000), std::invalid_argument);
}

TEST(MatDataTest, MatDataTest_ConstructorMemoryAllocationFailure1_Test) {
  EXPECT_THROW(MatData<int> mat(-1, 1000000000), std::bad_array_new_length);
}

TEST(MatDataTest, CopyConstructorInvalidMatData) {
  MatData<int> mat;
  EXPECT_THROW(MatData<int> mat_copy(mat), std::invalid_argument);
}

TEST(MatDataTest, AssignmentOperatorSelfAssignment) {
  MatData<int> mat(2, 2);
  mat = mat;
  // 自赋值不应抛出异常
  EXPECT_NO_THROW(mat = mat);
}

TEST(MatDataTest, AssignmentOperatorInvalidMatData) {
  MatData<int> mat;
  MatData<int> mat_copy(2, 2);
  EXPECT_THROW(mat_copy = mat, std::invalid_argument);
}

TEST(MatDataTest, MoveConstructor) {
  MatData<int> mat(2, 2);
  MatData<int> mat_move(std::move(mat));
  EXPECT_EQ(mat.GetRows(), 0);
  EXPECT_EQ(mat.GetCols(), 0);
  EXPECT_EQ(mat_move.GetRows(), 2);
  EXPECT_EQ(mat_move.GetCols(), 2);
}

TEST(MatDataTest, MoveAssignmentOperatorSelfAssignment) {
  MatData<int> mat(2, 2);
  mat = std::move(mat);
  // 自移动赋值不应抛出异常
  EXPECT_NO_THROW(mat = std::move(mat));
}

TEST(MatDataTest, IndexOperatorOutOfBounds) {
  MatData<int> mat(2, 2);
  EXPECT_THROW(mat(2, 2), std::invalid_argument);
  EXPECT_THROW(mat(3, 1), std::invalid_argument);
  EXPECT_THROW(mat(1, 3), std::invalid_argument);
}

TEST(MatDataTest, SwapRowsInvalidIndices) {
  MatData<int> mat(2, 2);
  EXPECT_EQ(mat.SwapRows(2, 1), ge::FAILED);
  EXPECT_EQ(mat.SwapRows(1, 2), ge::FAILED);
  EXPECT_EQ(mat.SwapRows(2, 2), ge::FAILED);
}

TEST(MatDataTest, RowsInvalidIndices) {
  MatData<int> mat(2, 2);
  MatData<int> row_mat;
  EXPECT_EQ(mat.Rows(2, 1, row_mat), ge::FAILED);
}

TEST(MatDataTest, ColInvalidIndices) {
  MatData<int> mat(2, 2);
  std::vector<int> col_data;
  EXPECT_EQ(mat.Col(2, col_data), ge::FAILED);
}

TEST(MatDataTest, RowInvalidIndices) {
  MatData<int> mat(2, 2);
  std::vector<int> row_data;
  EXPECT_EQ(mat.Row(2, row_data), ge::FAILED);
}

TEST(MatDataTest, PrintMatUninitialized) {
  MatData<int> mat;
  EXPECT_NO_THROW(mat.PrintMat());
}

TEST(MatDataTest, PrintMatToFileUninitialized) {
  MatData<int> mat;
  EXPECT_NO_THROW(mat.PrintMatToFile("test.txt"));
}

TEST(MatDataTest, PrintMatToFileOpenFailure) {
  MatData<int> mat(2, 2);
  EXPECT_NO_THROW(mat.PrintMatToFile("/invalid/path/test.txt"));
}

TEST(MatDataTest, ConstructorNormal) {
  MatData<int> mat(2, 2);
  EXPECT_EQ(mat.GetRows(), 2);
  EXPECT_EQ(mat.GetCols(), 2);
}

TEST(MatDataTest, CopyConstructorNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  MatData<int> mat_copy(mat);
  EXPECT_EQ(mat_copy.GetRows(), 2);
  EXPECT_EQ(mat_copy.GetCols(), 2);
  EXPECT_EQ(mat_copy(0, 0), 1);
  EXPECT_EQ(mat_copy(0, 1), 2);
  EXPECT_EQ(mat_copy(1, 0), 3);
  EXPECT_EQ(mat_copy(1, 1), 4);
}

TEST(MatDataTest, AssignmentOperatorNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  MatData<int> mat_assign;
  mat_assign = mat;
  EXPECT_EQ(mat_assign.GetRows(), 2);
  EXPECT_EQ(mat_assign.GetCols(), 2);
  EXPECT_EQ(mat_assign(0, 0), 1);
  EXPECT_EQ(mat_assign(0, 1), 2);
  EXPECT_EQ(mat_assign(1, 0), 3);
  EXPECT_EQ(mat_assign(1, 1), 4);
}

TEST(MatDataTest, MoveConstructorNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  MatData<int> mat_move(std::move(mat));
  EXPECT_EQ(mat_move.GetRows(), 2);
  EXPECT_EQ(mat_move.GetCols(), 2);
  EXPECT_EQ(mat_move(0, 0), 1);
  EXPECT_EQ(mat_move(0, 1), 2);
  EXPECT_EQ(mat_move(1, 0), 3);
  EXPECT_EQ(mat_move(1, 1), 4);
}

TEST(MatDataTest, MoveAssignmentOperatorNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  MatData<int> mat_move_assign;
  mat_move_assign = std::move(mat);
  EXPECT_EQ(mat_move_assign.GetRows(), 2);
  EXPECT_EQ(mat_move_assign.GetCols(), 2);
  EXPECT_EQ(mat_move_assign(0, 0), 1);
  EXPECT_EQ(mat_move_assign(0, 1), 2);
  EXPECT_EQ(mat_move_assign(1, 0), 3);
  EXPECT_EQ(mat_move_assign(1, 1), 4);
}

TEST(MatDataTest, IndexOperatorNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  EXPECT_EQ(mat(0, 0), 1);
  EXPECT_EQ(mat(0, 1), 2);
  EXPECT_EQ(mat(1, 0), 3);
  EXPECT_EQ(mat(1, 1), 4);
}

TEST(MatDataTest, SwapRowsNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  mat.SwapRows(0, 1);
  EXPECT_EQ(mat(0, 0), 3);
  EXPECT_EQ(mat(0, 1), 4);
  EXPECT_EQ(mat(1, 0), 1);
  EXPECT_EQ(mat(1, 1), 2);
}

TEST(MatDataTest, RowsNormal) {
  MatData<int> mat(3, 3);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(0, 2) = 3;
  mat(1, 0) = 4;
  mat(1, 1) = 5;
  mat(1, 2) = 6;
  mat(2, 0) = 7;
  mat(2, 1) = 8;
  mat(2, 2) = 9;
  MatData<int> sub_mat;
  mat.Rows(1, 2, sub_mat);
  EXPECT_EQ(sub_mat.GetRows(), 2);
  EXPECT_EQ(sub_mat.GetCols(), 3);
  EXPECT_EQ(sub_mat(0, 0), 4);
  EXPECT_EQ(sub_mat(0, 1), 5);
  EXPECT_EQ(sub_mat(0, 2), 6);
  EXPECT_EQ(sub_mat(1, 0), 7);
  EXPECT_EQ(sub_mat(1, 1), 8);
  EXPECT_EQ(sub_mat(1, 2), 9);
}

TEST(MatDataTest, ColNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  std::vector<int> col_data;
  mat.Col(1, col_data);
  EXPECT_EQ(col_data.size(), 2);
  EXPECT_EQ(col_data[0], 2);
  EXPECT_EQ(col_data[1], 4);
}

TEST(MatDataTest, RowNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  std::vector<int> row_data;
  mat.Row(1, row_data);
  EXPECT_EQ(row_data.size(), 2);
  EXPECT_EQ(row_data[0], 3);
  EXPECT_EQ(row_data[1], 4);
}

TEST(MatDataTest, PrintMatNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  EXPECT_NO_THROW(mat.PrintMat());
}

TEST(MatDataTest, PrintMatToFileNormal) {
  MatData<int> mat(2, 2);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 0) = 3;
  mat(1, 1) = 4;

  EXPECT_NO_THROW(mat.PrintMatToFile("test_output.txt"));
}

TEST(MatDataTest, NormalCase) {
  std::string input = "  a, b , c , d  ";
  std::vector<std::string> expected = {"a", "b", "c", "d"};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

TEST(MatDataTest, EmptyString) {
  std::string input = "";
  std::vector<std::string> expected = {};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

TEST(MatDataTest, NoDelimiter) {
  std::string input = "  a b c d  ";
  std::vector<std::string> expected = {"a b c d"};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

TEST(MatDataTest, MultipleDelimiters) {
  std::string input = "  a,,b,,c,,d  ";
  std::vector<std::string> expected = {"a", "b", "c", "d"};
  std::vector<std::string> result = MatData<double>::SplitString(input, ',');
  EXPECT_EQ(result, expected);
}

// 测试 ParseCSV 函数
TEST(MatDataTest, ParseCSVNormalCase) {
  // 创建一个临时 CSV 文件
  std::ofstream temp_file("test_normal.csv");
  temp_file << "1,2,3\n4,5,6\n7,8,9\n";
  temp_file.close();

  MatData<double> mat_data;
  ge::Status status = MatData<double>::ParseCSV("test_normal.csv", mat_data);
  EXPECT_EQ(status, ge::SUCCESS);
  EXPECT_EQ(mat_data.GetRows(), 3);
  EXPECT_EQ(mat_data.GetCols(), 3);
  EXPECT_EQ(mat_data(0, 0), 1);
  EXPECT_EQ(mat_data(0, 1), 2);
  EXPECT_EQ(mat_data(0, 2), 3);
  EXPECT_EQ(mat_data(1, 0), 4);
  EXPECT_EQ(mat_data(1, 1), 5);
  EXPECT_EQ(mat_data(1, 2), 6);
  EXPECT_EQ(mat_data(2, 0), 7);
  EXPECT_EQ(mat_data(2, 1), 8);
  EXPECT_EQ(mat_data(2, 2), 9);

  // 删除临时文件
  std::remove("test_normal.csv");
}

TEST(MatDataTest, ParseCSVFileNotFound) {
  MatData<double> mat_data;
  ge::Status status = MatData<double>::ParseCSV("non_existent_file.csv", mat_data);
  EXPECT_EQ(status, ge::FAILED);
}

TEST(MatDataTest, ParseCSVEmptyFile) {
  // 创建一个空文件
  std::ofstream temp_file("test_empty.csv");
  temp_file.close();

  MatData<double> mat_data;
  ge::Status status = MatData<double>::ParseCSV("test_empty.csv", mat_data);
  EXPECT_EQ(status, ge::SUCCESS);
  EXPECT_EQ(mat_data.GetRows(), 0);
  EXPECT_EQ(mat_data.GetCols(), 0);

  // 删除临时文件
  std::remove("test_empty.csv");
}

TEST(MatDataTest, ParseCSVInvalidData) {
  // 创建一个包含无效数据的 CSV 文件
  std::ofstream temp_file("test_invalid.csv");
  temp_file << "1,2,3\n4,invalid,6\n7,8,9\n";
  temp_file.close();

  MatData<double> mat_data;
  EXPECT_THROW(MatData<double>::ParseCSV("test_invalid.csv", mat_data), std::invalid_argument);

  // 删除临时文件
  std::remove("test_invalid.csv");
}
}  // namespace att