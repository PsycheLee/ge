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
#include "gtest/gtest.h"
#include <iostream>
#include <fstream>
#include "decision_tree/cache_gen/cache_gen.h"
#include "decision_tree/cache_gen/bit_mask_encoder.h"
#include "../common/code_printer.h"

namespace att {
namespace {
constexpr char kOutputShapeFileName[] = "output_shape.txt";
std::vector<uint64_t> GetVecFromFile(const std::string &file_name) {
  std::vector<uint64_t> numbers;
  std::ifstream file(file_name);
  if (!file.is_open()) {
    std::cout << "file name" << file_name << " is already open." << std::endl;
    return numbers;
  }
  std::string line;
  std::string token;
  // 读取文件的第一行
  if (std::getline(file, line)) {
    // 使用逗号作为分隔符来分割字符串
    std::istringstream iss(line);
    while (std::getline(iss, token, ',')) {
      try {
        uint64_t number = std::stoull(token);
        numbers.push_back(number);
      } catch (const std::invalid_argument &e) {
        std::cerr << "Invalid argument: " << e.what() << std::endl;
        return numbers;
      } catch (const std::out_of_range &e) {
        std::cerr << "Out of range: " << e.what() << std::endl;
        return numbers;
      }
    }
  }
  file.close();  // 关闭文件
  return numbers;
}

std::string GenInclude() {
  std::string define_str;
  return define_str.append("#include <array>\n")
      .append("#include <cstdint>\n")
      .append("#include <cstddef>\n")
      .append("#include <algorithm>\n");
}

std::string GenInputOutputLength(const std::vector<std::vector<uint64_t>> &input,
                                 const std::vector<std::vector<uint64_t>> &output) {
  std::string code;
  return code.append("constexpr size_t INPUT_LENGTH = ")
      .append(std::to_string(BitMaskEncoder(input).GetColSize())).append(";\n")
      .append("constexpr size_t OUTPUT_LENGTH = ")
      .append(std::to_string(BitMaskEncoder(output).GetColSize())).append(";\n");
}
}
using namespace att;
// using namespace ge::ascir_op;
class TestCacheGen : public ::testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {
    system("rm -rf *.cc");
    system("rm -rf *.out");
  }
};
static std::vector<std::vector<uint64_t>> short_inputs = {{8, 0, 38, 0, 4370, 71, 5, 17, 3, 1, 1, 30},
                                                          {0, 0, 39, 0, 318, 5, 7, 4, 2, 1, 2, 25},
                                                          {10, 0, 37, 0, 2453, 60, 359, 24, 3, 1, 1, 30},
                                                          {10, 0, 38, 0, 4198, 66, 1, 35, 1, 1, 1, 15}};

static std::vector<std::vector<uint64_t>> short_outputs = {{3, 0, 38, 0, 2393, 58, 2, 33, 1, 1, 1, 15},
                                                           {11, 0, 38, 1, 3775, 82, 32, 28, 3, 1, 1, 30},
                                                           {4, 0, 38, 0, 2360, 39, 285, 18, 3, 1, 1, 30},
                                                           {13, 0, 37, 2, 9115, 121, 144, 43, 3, 1, 1, 30}};

TEST_F(TestCacheGen, case0_gen_cache_and_execute_success) {
std::string main_code = R"(
#include <iostream>
int32_t main() {
  static std::array<uint64_t, 12> short_inputs = {
    8,0,38,0,4370,71,5,17,3,1,1,30
  };
  std::array<uint64_t, 12> outputs;
  if (!AttCache(short_inputs, outputs)) {
    return -1;
  }
  for (const auto &output : outputs) {
    std::cout << output << ",";
  }
  std::cout << std::endl;
  return 0;
})";
  ge::CodePrinter code_printer;
  CacheGen cache_gen(short_inputs, short_outputs);
  auto got_code = cache_gen.GenCode();
  EXPECT_TRUE(!got_code.empty());
  code_printer.AddLine(GenInclude());
  code_printer.AddLine(GenInputOutputLength(short_outputs, short_outputs));
  code_printer.AddLine(got_code);
  code_printer.AddLine(main_code);
  ASSERT_EQ(code_printer.SaveToFile("cache_gen.cpp"), ge::SUCCESS);
  ASSERT_EQ(system("g++ cache_gen.cpp -O0 -g -o gen_output.out"), 0);
  std::array<uint64_t, 12> short_outputs = {3, 0, 38, 0, 2393, 58, 2, 33, 1, 1, 1, 15};
  ASSERT_EQ(system(("./gen_output.out > " + std::string(kOutputShapeFileName)).c_str()), 0);
  auto got_vec = GetVecFromFile(kOutputShapeFileName);
  ASSERT_EQ(got_vec.size(), short_outputs.size());
  for (size_t i = 0UL; i < got_vec.size(); i++) {
    EXPECT_EQ(got_vec[i], short_outputs[i]) << " i=" << i << " when failed.";
  }
  ASSERT_EQ(system(("rm " + std::string(kOutputShapeFileName)).c_str()), 0);
}

TEST_F(TestCacheGen, case1_gen_cache_and_execute_success) {
std::string main_code = R"(
#include <iostream>
int32_t main() {
  static std::array<uint64_t, 12> short_inputs = {
    0, 0, 39, 0, 318, 5, 7, 4, 2, 1, 2, 25
  };
  std::array<uint64_t, 12> outputs;
  if (!AttCache(short_inputs, outputs)) {
    return -1;
  }
  for (const auto &output : outputs) {
    std::cout << output << ",";
  }
  std::cout << std::endl;
  return 0;
})";
  ge::CodePrinter code_printer;
  CacheGen cache_gen(short_inputs, short_outputs);
  auto got_code = cache_gen.GenCode();
  EXPECT_TRUE(!got_code.empty());
  code_printer.AddLine(GenInclude());
  code_printer.AddLine(GenInputOutputLength(short_outputs, short_outputs));
  code_printer.AddLine(got_code);
  code_printer.AddLine(main_code);
  ASSERT_EQ(code_printer.SaveToFile("cache_gen.cpp"), ge::SUCCESS);
  ASSERT_EQ(system("g++ cache_gen.cpp -O0 -g -o gen_output.out"), 0);
  std::array<uint64_t, 12> short_outputs = {11, 0, 38, 1, 3775, 82, 32, 28, 3, 1, 1, 30};
  ASSERT_EQ(system(("./gen_output.out > " + std::string(kOutputShapeFileName)).c_str()), 0);
  auto got_vec = GetVecFromFile(kOutputShapeFileName);
  ASSERT_EQ(got_vec.size(), short_outputs.size());
  for (size_t i = 0UL; i < got_vec.size(); i++) {
    EXPECT_EQ(got_vec[i], short_outputs[i]) << " i=" << i << " when failed.";
  }
  ASSERT_EQ(system(("rm " + std::string(kOutputShapeFileName)).c_str()), 0);
}
}