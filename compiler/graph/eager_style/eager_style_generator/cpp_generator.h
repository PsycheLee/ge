/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_CPP_GENERATOR_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_CPP_GENERATOR_H_
#include "utils.h"
#include <sstream>
#include "graph/op_desc.h"
#include "generator_interface.h"
#include "c_generator.h"

namespace ge {
namespace es {
class DefaultValueHelper {
 public:
  explicit DefaultValueHelper(const OpDescPtr &op) {
    bool has_required_attr = false;
    for (const auto &attr : GetAllIrAttrsNamesAndTypeInOrder(op)) {
      if (attr.is_required) {
        has_required_attr = true;
        attr_names_to_default_.clear();
      } else {
        attr_names_to_default_[attr.name] = true;
      }
    }
    if (has_required_attr) {
      return;
    }
    for (const auto &ir_in : op->GetIrInputs()) {
      if (ir_in.second == kIrInputOptional) {
        input_names_to_default_[ir_in.first] = true;
      } else {
        input_names_to_default_.clear();
      }
    }
  }

  bool IsInputHasDefault(const std::string &name) const {
    return input_names_to_default_.count(name) > 0;
  }
  bool IsAttrHasDefault(const std::string &name) const {
    return attr_names_to_default_.count(name) > 0;
  }

 private:
  std::unordered_map<std::string, bool> input_names_to_default_;
  std::unordered_map<std::string, bool> attr_names_to_default_;
};

class CppGenerator : public ICodeGenerator {
 public:
  void GenOp(const OpDescPtr &op) override {
    // 只有一个hpp
    std::stringstream h_stream("");
    GenPerOpHHead(op->GetType(), h_stream);
    GenDeclaration(op, h_stream);
    GenFuncBody(op, h_stream);
    GenPerOpHTail(h_stream);
    op_type_to_hss_[op->GetType()] = std::move(h_stream);
  }

  void ResetWhenGenFailed(const OpDescPtr &op) override {
    op_type_to_hss_.erase(op->GetType());
  }

  void GenAggregateHeader() override {
    GenAggregateHHead();
  }

  void GenAggregateIncludes(const std::vector<std::string> &sorted_op_types) override {
    for (const auto &opType : sorted_op_types) {
      hss_ << "#include \"" << PerOpHeaderFileName(opType) << "\"\n";
    }
    GenAggregateHTail();
  }

  std::string GetAggregateFileName() const override {
    return "es_" + module_name_ + "_ops.h";
  }

  std::stringstream &GetAggregateContentStream() override {
    return hss_;
  }

  std::string GetPerOpFileName(const std::string &op_type) const override {
    return PerOpHeaderFileName(op_type);
  }

  const std::unordered_map<std::string, std::stringstream> &GetPerOpContents() const override {
    return op_type_to_hss_;
  }

  void GenPerOpFiles(const std::string &output_dir, const std::vector<std::string> &op_types) override {
    // 生成hpp
    WritePerOpFiles(output_dir, op_types, GetPerOpContents(),
                    [this](const std::string &op_type) { return GetPerOpFileName(op_type); });
  }

  std::string GetGeneratorName() const override {
    return "C++ generator";
  }

  std::string GetCommentStart() const override {
    return "/**";
  }

  std::string GetCommentEnd() const override {
    return " */";
  }

  std::string GetCommentLinePrefix() const override {
    return " * ";
  }

  // 设置模块名，用于生成保护宏
  void SetModuleName(const std::string &module_name) {
    module_name_ = module_name;
  }

  // 设置保护宏前缀
  void SetHGuardPrefix(const std::string &h_guard_prefix) {
    h_guard_prefix_ = h_guard_prefix;
  }

  static std::string PerOpHeaderFileName(const std::string &op_type) {
    return std::string("es_") + op_type + ".h";
  }

  void GenAggregateHHead() {
    GenCopyright(hss_);
    hss_ << "#ifndef " << MakeGuardFromModule() << std::endl;
    hss_ << "#define " << MakeGuardFromModule() << std::endl;
    hss_ << std::endl;
  }
  void GenAggregateHTail() {
    hss_ << "#endif  // " << MakeGuardFromModule() << std::endl;
  }

 private:
  std::string MakeGuardFromModule() const {
    return ge::es::MakeGuardFromModule(module_name_, h_guard_prefix_, "_OPS_CPP_H");
  }

  std::string MakeGuardFromOp(const std::string &op_type) {
    return ge::es::MakeGuardFromOp(op_type, h_guard_prefix_, "_CPP_H_");
  }
  void GenPerOpHHead(const std::string &op_type, std::stringstream &ss) {
    GenCopyright(ss);
    ss << "\n#ifndef " << MakeGuardFromOp(op_type) << "\n";
    ss << "#define " << MakeGuardFromOp(op_type) << "\n";
    ss << "#include <utility>\n";
    ss << "#include \"es_tensor_holder.h\"\n";
    ss << "#include \"es_graph_builder.h\"\n";
    ss << "#include \"" << CGenerator::PerOpHeaderFileName(op_type) << "\"\n";
    ss << R"(namespace ge {
namespace es {
)" << std::endl;
  }
  static void GenPerOpHTail(std::stringstream &ss) {
    ss << R"(}  // namespace es
}  // namespace ge)"
       << std::endl;
    ss << "#endif\n";
  }
  static std::string CppOutputStructName(const OpDescPtr &op) {
    return op->GetType() + "Output";
  }
  static std::string GenCppOutputStructDef(const OpDescPtr &op) {
    std::stringstream ss;
    ss << "struct " << CppOutputStructName(op) << " {" << std::endl;
    for (const auto &ir_out : op->GetIrOutputs()) {
      if (ir_out.second == kIrOutputDynamic) {
        ss << "  std::vector<EsTensorHolder> ";
      } else {
        ss << "  EsTensorHolder ";
      }
      ss << OutName(ir_out.first) << ";" << std::endl;
    }
    ss << "};";
    return ss.str();
  }
  static std::string GetAttrDeclaration(const IrAttrInfo &attr) {
    return attr.type_info.cpp_api_type + AttrName(attr.name);
  }

  static void GenDeclaration(const OpDescPtr &op, std::stringstream &hss) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        hss << "inline EsTensorHolder ";
        break;
      case OutputType::kMultiOutput:
        hss << GenCppOutputStructDef(op) << std::endl;
        hss << "inline " << CppOutputStructName(op) << " ";
        break;
      default:
        throw std::runtime_error("Invalid output type");
    }
    hss << op->GetTypePtr() << "(";
    const auto dv = DefaultValueHelper(op);

    bool first = true;
    for (const auto &in : op->GetIrInputs()) {
      if (first) {
        first = false;
      } else {
        hss << ", ";
      }
      if (in.second == kIrInputRequired || in.second == kIrInputOptional) {
        hss << "const EsTensorHolder &" << InName(in.first);
        if (dv.IsInputHasDefault(in.first)) {
          hss << "=nullptr";
        }
      } else {
        hss << "const std::vector<EsTensorHolder> &" << InName(in.first);
      }
    }
    if (first) {  // no inputs
      hss << "const EsGraphBuilder &owner_graph";
    }

    for (const auto &attr : GetAllIrAttrsNamesAndTypeInOrder(op)) {
      hss << ", ";
      hss << GetAttrDeclaration(attr);
      if (dv.IsAttrHasDefault(attr.name)) {
        hss << "=" << GetDefaultValueString(op, attr.name, attr.type_info.av_type);
      }
    }
    hss << ")";
  }
  static void GenPassInputs(const OpDescPtr &op, std::stringstream &hss) {
    bool first = true;
    for (const auto &in : op->GetIrInputs()) {
      if (first) {
        first = false;
      } else {
        hss << ", ";
      }
      if (in.second == kIrInputRequired || in.second == kIrInputOptional) {
        hss << InName(in.first) << ".GetCTensorHolder()";
      } else {
        hss << "esb_" + InName(in.first) << ".data(), static_cast<int64_t>(esb_" + InName(in.first) << ".size())";
      }
    }
    if (first) {  // no inputs
      hss << "owner_graph.GetCGraphBuilder()";
    }

    for (const auto &attr : GetAllIrAttrsNamesAndTypeInOrder(op)) {
      hss << ", ";
      if (attr.type_info.is_list_type) {
        if (strcmp(attr.type_info.av_type, "VT_LIST_BOOL") == 0) {
          hss << "static_cast<const bool *>(static_cast<const void *>(" << AttrName(attr.name)
              << ".data())), static_cast<int64_t>(" << AttrName(attr.name) << ".size())";
        } else {
          hss << AttrName(attr.name) << ".data(), static_cast<int64_t>(" << AttrName(attr.name) << ".size())";
        }
      } else {
        hss << AttrName(attr.name);
      }
    }
  }
  static void GenFuncBody(const OpDescPtr &op, std::stringstream &hss) {
    hss << " {" << std::endl;
    for (const auto &in : op->GetIrInputs()) {
      if (in.second == kIrInputDynamic) {
        hss << "  auto esb_" << InName(in.first) << " = TensorsToEsCTensorHolders(" << InName(in.first) << ");"
            << std::endl;
      }
    }

    hss << "  auto out = " << CGenerator::FuncName(op->GetType()) << "(";
    GenPassInputs(op, hss);
    hss << ");" << std::endl;

    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        hss << "  return out;" << std::endl;
        break;
      case OutputType::kMultiOutput: {
        hss << "  return {";
        bool first = true;
        for (const auto &ir_out : op->GetIrOutputs()) {
          if (first) {
            first = false;
          } else {
            hss << ", ";
          }
          if (ir_out.second == kIrOutputDynamic) {
            throw std::runtime_error("Does not support op with dynamic output");
          }
          hss << "out." << OutName(ir_out.first);
        }
        hss << "};" << std::endl;
        break;
      }
      default:
        throw std::runtime_error("Invalid output type");
    }

    hss << "}" << std::endl;
  }

 private:
  std::stringstream hss_;
  std::unordered_map<std::string, std::stringstream> op_type_to_hss_;
  std::string module_name_{};
  std::string h_guard_prefix_{};
};
}  // namespace es
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_CPP_GENERATOR_H_
