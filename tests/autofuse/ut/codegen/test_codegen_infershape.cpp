/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "gtest/gtest.h"
#include "node_utils_ex.h"
#include "graph_utils.h"
#include "codegen_infershape.h"
#include "codegen.h"
#include <fstream>
#include <string>
#include <filesystem>

using namespace ge;

namespace {
std::pair<int, std::string> execute_command(const std::string& command) {
  std::array<char, 128> buffer;
  std::string output;
  std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(command.c_str(), "r"), pclose);

  if (!pipe) {
    throw std::runtime_error("Failed to open pipe");
  }

  while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
    output += buffer.data();
  }

  return {WEXITSTATUS(pclose(pipe.release())), output};
}

bool CompileCodegenCode(const std::string& code) {
  std::string cmake_dir = CMAKE_BINARY_DIR;
  // 临时目录
  std::string temp_dir = cmake_dir + "/tests/ut/temp_compile_codegen_infershpe";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);
  // 生成的 C++ 文件路径
  std::string source_file = temp_dir + "/temp_codegen_infershape.cpp";
  // 生成 C++ 代码
  std::ofstream source_stream(source_file);
  source_stream << code << R"(
        int main() {
            return 0;
        }
    )";
  source_stream.close();
  // 头文件路径
  std::string ascend_install_path = ASCEND_INSTALL_PATH;
  std::string include_path = "-I" + ascend_install_path + "/include/ ";
  // 编译代码
  std::string compile_command = "g++ -std=c++17 " + include_path + " " + source_file;
  auto [compile_exit_code, compile_output] = execute_command(compile_command);
  // 清理临时目录
  std::filesystem::remove_all(temp_dir);
  return compile_exit_code == 0;
}
}

class CodegenInfershapeTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST(CodegenInfershapeTest, TestInfershapeFunc) {
  vector<vector<std::string>> symbol_shape_str{{"s0 + s1", "s1 * s2", "s2 - s1"}};
  codegen::InfershapeGen testGen;
  std::map<std::string, std::string> shape_info = {{"s0", "GetDimValueFromGraphInputData(0, 1);"},
                                                   {"s1", "GetDimValueFromGraphInputData(1, 1);"},
                                                   {"s2", "GetDimValueFromGraphInputData(2, 1);"}};
  std::string code = testGen.GenInferShapeFunc(symbol_shape_str, shape_info);
  std::string expect = ""
      "#include \"cmath\"\n"
      "#include \"unordered_map\"\n"
      "#include \"exe_graph/runtime/infer_shape_context.h\"\n"
      "namespace ge {\n"
      "namespace  {\n"
      "#define Max(a, b) (std::max(a, b))\n"
      "#define Min(a, b) (std::min(a, b))\n"
      "#define Pow(a, b) (std::pow(a, b))\n"
      "#define Exp(a) (std::exp(a))\n"
      "#define Log(a) (std::log(a))\n"
      "#define Sqrt(a) (std::sqrt(a))\n"
      "#define Ceiling(a) (std::ceil(a))\n"
      "#define Floor(a) (std::floor(a))\n"
      "#define Abs(a) (std::abs(a))\n"
      "#define Rational(a, b) (static_cast<double>(a) / static_cast<double>(b))\n"
      "\n"
      "class GetInputFromGraphDataContext : public gert::InferShapeContext {\n"
      " public:\n"
      "  /**\n"
      "   * 根据输入data_index,以及dim值获取本次执行时GE图中data_index输入中第idx维度的dim值,该接口仅用于GE图中节点的shape符号化后,\n"
      "   * 使用符号化shape codegen出infershape代码中使用,目的是能codegen出来的infershape代码执行时能正确获取本次执行时图上输入的shape。\n"
      "   * 手写算子infer_shape函数不建议使用该接口,使用该接口可能会导致未定义行为。\n"
      "   *\n"
      "   * @param data_index 计算图中Data输入的index,根据index获取本次执行时该Data节点的shape;\n"
      "   * @param idx 第idx个维度;\n"
      "   * @return 第data_index个Data节点的shape中第idx维度的dim值,data_index或idx非法时,返回std::numeric_limits<int64_t>::min()。\n"
      "   */\n"
      "  int64_t GetDimValueFromGraphInputData(const size_t data_index, const size_t idx) const {\n"
      "    auto *shape = GetInputPointer<gert::Shape>(data_index);\n"
      "    if (shape == nullptr) {\n"
      "      return gert::Shape::kInvalidDimValue;\n"
      "    }\n"
      "    return shape->GetDim(idx);\n"
      "  }\n"
      "};\n"
      "static_assert(std::is_standard_layout<GetInputFromGraphDataContext>::value, \"The class GetInputFromGraphDataContext must be a POD\");\n"
      "\n"
      "} // namespace \n"
      "} // namespace ge\n"
      "extern \"C\" ge::graphStatus InferShape(ge::GetInputFromGraphDataContext *context)\n"
      "{\n"
      "  auto s0 = context->GetDimValueFromGraphInputData(0, 1);\n"
      "  auto s1 = context->GetDimValueFromGraphInputData(1, 1);\n"
      "  auto s2 = context->GetDimValueFromGraphInputData(2, 1);\n"
      "\n"
      "  context->GetOutputShape(0)->SetDimNum(0);\n"
      "  context->GetOutputShape(0)->AppendDim(s0 + s1);\n"
      "  context->GetOutputShape(0)->AppendDim(s1 * s2);\n"
      "  context->GetOutputShape(0)->AppendDim(s2 - s1);\n"
      "  return ge::GRAPH_SUCCESS;\n"
      "}\n";
  EXPECT_EQ(code, expect);
}

TEST(CodegenInfershapeTest, TestInfershapeFunc_Compile_NOK) {
  codegen::CodegenOptions opt;
  codegen::Codegen codegen(opt);
  vector<vector<std::string>> symbol_shape_str{{"s1", "s1 * s2", "s2 - s1"}};
  std::map<std::string, std::string> shape_info;
  std::string code = codegen.GenerateInferShape(symbol_shape_str, shape_info);

  ASSERT_TRUE(!CompileCodegenCode(code));
}

TEST(CodegenInfershapeTest, TestInfershapeFunc_Compile_OK) {
  codegen::CodegenOptions opt;
  codegen::Codegen codegen(opt);
  vector<vector<std::string>> symbol_shape_str{{"1", "2", "3"}};
  std::map<std::string, std::string> shape_info;
  std::string code = codegen.GenerateInferShape(symbol_shape_str, shape_info);

  ASSERT_TRUE(CompileCodegenCode(code));
}