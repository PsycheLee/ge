/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "codegen_infershape.h"
#include "common/ge_common/debug/log.h"
#include "proto/ge_ir.pb.h"
#include "code_printer.h"

namespace codegen {
void InfershapeGen::GenInferDefine(ge::CodePrinter &printer) const {
  printer.AddNamespaceBegin("");
  printer.AddLine(
      "#define Max(a, b) (std::max(a, b))\n"
      "#define Min(a, b) (std::min(a, b))\n"
      "#define Pow(a, b) (std::pow(a, b))\n"
      "#define Exp(a) (std::exp(a))\n"
      "#define Log(a) (std::log(a))\n"
      "#define Sqrt(a) (std::sqrt(a))\n"
      "#define Ceiling(a) (std::ceil(a))\n"
      "#define Abs(a) (std::abs(a))\n"
      "#define Rational(a, b) (static_cast<double>(a) / static_cast<double>(b))\n");
  printer.AddLine(
      "class GetInputFromGraphDataContext : public gert::InferShapeContext {\n"
      " public:\n"
      "  /**\n"
      "   * "
      "根据输入data_index,以及dim值获取本次执行时GE图中data_index输入中第idx维度的dim值,"
      "该接口仅用于GE图中节点的shape符号化后,\n"
      "   * 使用符号化shape "
      "codegen出infershape代码中使用,目的是能codegen出来的infershape代码执行时能正确获取本次执行时图上输入的shape。\n"
      "   * 手写算子infer_shape函数不建议使用该接口,使用该接口可能会导致未定义行为。\n"
      "   *\n"
      "   * @param data_index 计算图中Data输入的index,根据index获取本次执行时该Data节点的shape;\n"
      "   * @param idx 第idx个维度;\n"
      "   * @return "
      "第data_index个Data节点的shape中第idx维度的dim值,data_index或idx非法时,返回std::numeric_limits<int64_t>::min()"
      "。\n"
      "   */\n"
      "  int64_t GetDimValueFromGraphInputData(const size_t data_index, const size_t idx) const {\n"
      "    auto *shape = GetInputPointer<gert::Shape>(data_index);\n"
      "    if (shape == nullptr) {\n"
      "      return gert::Shape::kInvalidDimValue;\n"
      "    }\n"
      "    return shape->GetDim(idx);\n"
      "  }\n"
      "};\n"
      "static_assert(std::is_standard_layout<GetInputFromGraphDataContext>::value, \"The class "
      "GetInputFromGraphDataContext must be a POD\");"
      "\n");
  printer.AddNamespaceEnd("");
}

std::string InfershapeGen::GenInferShapeFunc(const std::vector<std::vector<std::string>> &symbol_shape_str,
                                             const std::map<std::string, std::string> &shape_info) const {
  ge::CodePrinter printer;
  const std::string k2Space = "  ";
  printer.AddInclude("cmath");
  printer.AddInclude("unordered_map");
  printer.AddInclude("exe_graph/runtime/infer_shape_context.h");
  printer.AddNamespaceBegin("ge");
  InfershapeGen::GenInferDefine(printer);

  if (shape_info.empty()) {
    GELOGE(ge::FAILED, "GenInferShapeFuncForOneNode shape_info is empty.");
    return "";
  }

  std::string common_get_input_str;
  for (const auto &it : shape_info) {
    common_get_input_str += (k2Space + "auto " + it.first + " = context->" + it.second + "\n");
  }

  printer.DefineFuncBegin("graphStatus", "InferShape", "GetInputFromGraphDataContext *context");
  printer.AddLine(common_get_input_str);

  for (size_t i = 0U; i < symbol_shape_str.size(); ++i) {
    printer.AddLine(k2Space + "context->GetOutputShape(" + std::to_string(i) + ")->SetDimNum(0);");
    for (const auto &sym_expr : symbol_shape_str[i]) {
      printer.AddLine(k2Space + "context->GetOutputShape(" + std::to_string(i) + ")->AppendDim(" + sym_expr + ");");
    }
  }

  printer.AddLine(k2Space + "return GRAPH_SUCCESS;");
  printer.DefineFuncEnd();
  printer.AddNamespaceEnd("ge");

  return printer.GetOutputStr();
}
}  // namespace codegen