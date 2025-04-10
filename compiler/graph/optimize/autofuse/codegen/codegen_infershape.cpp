/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "codegen_infershape.h"
#include "code_printer.h"
namespace codegen {
namespace {
std::string GetFileHeaderDefine() {
  std::string file_header_str = R"(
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
)";
  return file_header_str;
}
}

std::string InfershapeGen::GenInferShapeFunc(const std::vector<std::vector<std::string>> &symbol_shape_str,
                                             const std::map<std::string, std::string> &shape_info) const {
  ge::CodePrinter printer;
  const std::string blank_space = "  ";
  printer.AddLine(GetFileHeaderDefine());

  std::string common_get_input_str;
  for (const auto &it : shape_info) {
    // todo:兼容上库，修改获取符号的方式,后续采用lambda表达式方式获取符号
    if (!it.second.empty() && it.second[0] == '[') {
      common_get_input_str += (blank_space + "auto " + it.first + " = " + it.second + ";\n");
    } else {
      common_get_input_str += (blank_space + "auto " + it.first + " = context->" + it.second + ";\n");
    }
  }

  printer.DefineFuncBegin("extern \"C\" ge::graphStatus", "InferShape", "gert::InferShapeSymbolEvalContext *context");
  printer.AddLine(common_get_input_str);

  for (size_t i = 0U; i < symbol_shape_str.size(); ++i) {
    printer.AddLine(blank_space + "context->GetOutputShape(" + std::to_string(i) + ")->SetDimNum(0);");
    for (const auto &sym_expr : symbol_shape_str[i]) {
      printer.AddLine(blank_space + "context->GetOutputShape(" + std::to_string(i) + ")->AppendDim(" + sym_expr + ");");
    }
  }

  printer.AddLine(blank_space + "return ge::GRAPH_SUCCESS;");
  printer.DefineFuncEnd();

  return printer.GetOutputStr();
}
}  // namespace codegen