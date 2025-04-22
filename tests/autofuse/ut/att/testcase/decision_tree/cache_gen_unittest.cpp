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
class CacheGenUnittest : public ::testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {
    system("rm -rf *.o");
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

TEST_F(CacheGenUnittest, case0_bit_encoder_success) {
  BitMaskEncoder input_bit_mask_encoder(short_inputs);
  EXPECT_EQ(input_bit_mask_encoder.DecodeShapes().size(), short_inputs.size());
  auto max_size = std::max(input_bit_mask_encoder.GetEncodedShapes().size(), short_inputs.size());
  for (size_t i = 0; i < max_size; i++) {
    EXPECT_EQ(input_bit_mask_encoder.DecodeShapes()[i], short_inputs[i]);
  }
}

TEST_F(CacheGenUnittest, case1_bit_encoder_success) {
  BitMaskEncoder output_bit_mask_encoder(short_outputs);
  auto max_size = std::max(output_bit_mask_encoder.DecodeShapes().size(), short_outputs.size());
  for (size_t i = 0; i < max_size; i++) {
    EXPECT_EQ(output_bit_mask_encoder.DecodeShapes()[i], short_outputs[i]);
  }
}

TEST_F(CacheGenUnittest, case1_gen_cache_success) {
  ge::CodePrinter code_printer;
  CacheGen cache_gen(short_inputs, short_outputs);
  auto got_code = cache_gen.GenCode();
  EXPECT_TRUE(!got_code.empty());
  code_printer.AddLine(GenInclude());
  code_printer.AddLine(GenInputOutputLength(short_inputs, short_outputs));
  code_printer.AddLine(got_code);
  ASSERT_EQ(code_printer.SaveToFile("att_cache_gen.cc"), ge::SUCCESS);
  ASSERT_EQ(system("g++ -c att_cache_gen.cc -o att_cache_gen.o"), 0);
}

TEST_F(CacheGenUnittest, case2_gen_cache_success) {
  ge::CodePrinter code_printer;
  CacheGen cache_gen(short_inputs, short_outputs);
  auto got_code = cache_gen.GenCode();
  EXPECT_TRUE(!got_code.empty());
  code_printer.AddLine(GenInclude());
  code_printer.AddLine(GenInputOutputLength(short_inputs, short_outputs));
  code_printer.AddLine(got_code);
  ASSERT_EQ(code_printer.SaveToFile("att_cache_gen.cc"), ge::SUCCESS);
  ASSERT_EQ(system("g++ -c att_cache_gen.cc -o att_cache_gen.o"), 0);
}
}