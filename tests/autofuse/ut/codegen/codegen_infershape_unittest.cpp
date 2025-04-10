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

class UTestCodegenInfershape : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST(UTestCodegenInfershape, TestInfershapeFunc) {
  vector<vector<std::string>> symbol_shape_str{{"s0 + s1", "s1 * s2", "s2 - s1"}};
  codegen::InfershapeGen testGen;
  std::map<std::string, std::string> shape_info = {{"s0", "GetDimValueFromGraphInputData(0, 1)"},
                                                   {"s1", "GetDimValueFromGraphInputData(1, 1)"},
                                                   {"s2", "GetDimValueFromGraphInputData(2, 1)"}};
  std::string code = testGen.GenInferShapeFunc(symbol_shape_str, shape_info);
  std::string expect = R"(
#include <cmath>
#include <unordered_map>
#include "exe_graph/runtime/infer_shape_context.h"

namespace gert {
namespace {
#define Max(a, b) ((a) > (b) ? (a) : (b))
#define Min(a, b) ((a) < (b) ? (a) : (b))
#define Pow(a, b) (std::pow(a, b))
#define Exp(a) (std::exp(a))
#define Log(a) (std::log(a))
#define Sqrt(a) (std::sqrt(a))
#define Ceiling(a) (std::ceil(a))
#define Floor(a) (std::floor(a))
#define Abs(a) (std::abs(a))
#define Rational(a, b) (static_cast<double>(a) / static_cast<double>(b))

class InferShapeSymbolEvalContext : public gert::InferShapeContext {
 public:
  int64_t GetDimValueFromGraphInputData(size_t data_index, size_t idx) const {
    auto *shape = GetInputPointer<gert::Shape>(data_index);
    if (shape == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return shape->GetDim(idx);
  }
  const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
    auto *tensor = GetInputPointer<gert::Tensor>(data_index);
    if (tensor == nullptr) {
      return nullptr;
    }
    return tensor;
  }
};
static_assert(std::is_standard_layout<InferShapeSymbolEvalContext>::value,
              "The class InferShapeSymbolEvalContext must be a POD");
} // namespace
} // namespace gert

extern "C" ge::graphStatus InferShape(gert::InferShapeSymbolEvalContext *context)
{
  auto s0 = context->GetDimValueFromGraphInputData(0, 1);
  auto s1 = context->GetDimValueFromGraphInputData(1, 1);
  auto s2 = context->GetDimValueFromGraphInputData(2, 1);

  context->GetOutputShape(0)->SetDimNum(0);
  context->GetOutputShape(0)->AppendDim(s0 + s1);
  context->GetOutputShape(0)->AppendDim(s1 * s2);
  context->GetOutputShape(0)->AppendDim(s2 - s1);
  return ge::GRAPH_SUCCESS;
}
)";
  EXPECT_EQ(code, expect);
}

TEST(UTestCodegenInfershape, TestInfershapeFuncWithLambda) {
  vector<vector<std::string>> symbol_shape_str{{"s0 + s1", "s1 * s2", "s2 - s1"}};
  codegen::InfershapeGen testGen;
  std::string s0_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s1_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s2_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";

  std::map<std::string, std::string> shape_info = {{"s0", s0_source},
                                                   {"s1", s1_source},
                                                   {"s2", s2_source}};
  std::string code = testGen.GenInferShapeFunc(symbol_shape_str, shape_info);
  std::string expect = R"(
#include <cmath>
#include <unordered_map>
#include "exe_graph/runtime/infer_shape_context.h"

namespace gert {
namespace {
#define Max(a, b) ((a) > (b) ? (a) : (b))
#define Min(a, b) ((a) < (b) ? (a) : (b))
#define Pow(a, b) (std::pow(a, b))
#define Exp(a) (std::exp(a))
#define Log(a) (std::log(a))
#define Sqrt(a) (std::sqrt(a))
#define Ceiling(a) (std::ceil(a))
#define Floor(a) (std::floor(a))
#define Abs(a) (std::abs(a))
#define Rational(a, b) (static_cast<double>(a) / static_cast<double>(b))

class InferShapeSymbolEvalContext : public gert::InferShapeContext {
 public:
  int64_t GetDimValueFromGraphInputData(size_t data_index, size_t idx) const {
    auto *shape = GetInputPointer<gert::Shape>(data_index);
    if (shape == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return shape->GetDim(idx);
  }
  const gert::Tensor *GetGraphInputTensor(size_t data_index) const {
    auto *tensor = GetInputPointer<gert::Tensor>(data_index);
    if (tensor == nullptr) {
      return nullptr;
    }
    return tensor;
  }
};
static_assert(std::is_standard_layout<InferShapeSymbolEvalContext>::value,
              "The class InferShapeSymbolEvalContext must be a POD");
} // namespace
} // namespace gert

extern "C" ge::graphStatus InferShape(gert::InferShapeSymbolEvalContext *context)
{
  auto s0 = [&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  auto s1 = [&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();
  auto s2 = [&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }();

  context->GetOutputShape(0)->SetDimNum(0);
  context->GetOutputShape(0)->AppendDim(s0 + s1);
  context->GetOutputShape(0)->AppendDim(s1 * s2);
  context->GetOutputShape(0)->AppendDim(s2 - s1);
  return ge::GRAPH_SUCCESS;
}
)";
  EXPECT_EQ(code, expect);
}

TEST(UTestCodegenInfershape, TestInfershapeFunc_Compile_OK_WithLambda) {
  codegen::CodegenOptions opt;
  codegen::Codegen codegen(opt);
  vector<vector<std::string>> symbol_shape_str{{"s1", "s1 * s2", "s2 - s1"}};
  std::string s0_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(0);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s1_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(1);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";
  std::string s2_source = R"([&]() -> int64_t {
    auto *tensor = context->GetGraphInputTensor(2);
    if (tensor == nullptr) {
      return gert::Shape::kInvalidDimValue;
    }
    return tensor->GetOriginShape().GetDim(1);
  }())";

  std::map<std::string, std::string> shape_info = {{"s0", s0_source},
                                                   {"s1", s1_source},
                                                   {"s2", s2_source}};
  std::string code = codegen.GenerateInferShape(symbol_shape_str, shape_info);

  ASSERT_TRUE(CompileCodegenCode(code));
}

TEST(UTestCodegenInfershape, TestInfershapeFunc_Compile_NOK) {
  codegen::CodegenOptions opt;
  codegen::Codegen codegen(opt);
  vector<vector<std::string>> symbol_shape_str{{"s1", "s1 * s2", "s2 - s1"}};
  std::map<std::string, std::string> shape_info;
  std::string code = codegen.GenerateInferShape(symbol_shape_str, shape_info);

  ASSERT_TRUE(!CompileCodegenCode(code));
}

TEST(UTestCodegenInfershape, TestInfershapeFunc_Compile_OK) {
  codegen::CodegenOptions opt;
  codegen::Codegen codegen(opt);
  vector<vector<std::string>> symbol_shape_str{{"1", "2", "3"}};
  std::map<std::string, std::string> shape_info;
  std::string code = codegen.GenerateInferShape(symbol_shape_str, shape_info);

  ASSERT_TRUE(CompileCodegenCode(code));
}