/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_CPP_GENERATOR_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_CPP_GENERATOR_H_
#include "utils.h"
#include <sstream>
#include "graph/op_desc.h"
#include "generator_interface.h"
#include "c_generator.h"
#include "history/history_registry_interface.h"
#include "history/ir_proto_codec.h"

namespace ge {
namespace es {
class CppGenerator : public ICodeGenerator {
 public:
  void GenOp(const OpDescPtr &op) override {
    std::vector<std::string> warnings;
    const auto ir_proto = ge::es::history::IrProtoCodec::FromOpDesc(op);
    ge::es::history::HistoryContext history; //TTODO:替换为LoadHistoryChain
    const auto plan = ge::es::history::PlanCppOverloads(ir_proto, history, warnings);
    GenOpWithPlan(op, plan);
  }

  void GenOpWithPlan(const OpDescPtr &op, const ge::es::history::OverloadPlan &plan) {
    std::stringstream h_stream("");
    const bool has_tensor_like = HasTensorLikeSignature(plan.signatures);
    GenPerOpHHead(op, h_stream, has_tensor_like);
    GenOutputStructIfNeeded(op, h_stream);
    GenCommentsIfNeeded(op, h_stream, has_tensor_like);
    for (const auto &sig : plan.signatures) {
      GenSignature(op, sig, h_stream);
    }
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

  // 设置历史原型库分包目录
  void SetHistoryRegistry(const std::string &history_registry) {
    history_registry_ = history_registry;
  }

  // 设置当前版本号
  void SetReleaseVersion(const std::string &release_version) {
    release_version_ = release_version;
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
  void GenPerOpHHead(const OpDescPtr &op, std::stringstream &ss, bool support_tensor_like) {
    GenCopyright(ss);
    std::string op_type = op->GetType();
    ss << "\n#ifndef " << MakeGuardFromOp(op_type) << "\n";
    ss << "#define " << MakeGuardFromOp(op_type) << "\n";
    ss << "#include <utility>\n";
    ss << "#include \"es_tensor_holder.h\"\n";
    ss << "#include \"es_graph_builder.h\"\n";
    if (support_tensor_like) {
      ss << "#include \"es_tensor_like.h\"\n";
      ss << "#include \"es_log.h\"\n";
      ss << "#include <iostream>\n";
    }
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
      ss << OutName(ir_out.first, op) << ";" << std::endl;
    }
    ss << "};";
    return ss.str();
  }
  static std::string GetCppDynamicOutputDef(const OpDescPtr &op) {
    if (op->GetIrOutputs().size() == 1) {
      return "inline std::vector<EsTensorHolder> ";
    } else {
      std::stringstream ss;
      ss << "inline " << CppOutputStructName(op) << " ";
      return ss.str();
    }
  }
  static std::string GenSubgraphPassIn(const OpDescPtr &op, const ge::es::history::Signature &sig) {
    std::stringstream ss;
    for (const auto &ir_subgraph : op->GetOrderedSubgraphIrNames()) {
      const auto *subgraph_param = FindSubgraphParam(op, sig, ir_subgraph.first, ir_subgraph.second);
      const std::string subgraph_name = subgraph_param == nullptr
                                        ? SubgraphName(ir_subgraph.first)
                                        : NormalizeParamName(op, *subgraph_param);
      ss << ", ";
      if (ir_subgraph.second == kStatic) {
        ss << "static_cast<EsCGraph *>(static_cast<void *>(" << subgraph_name << ".release()))";
      } else {
        ss << "GeGraphsToEsCGraphs(std::move(" << subgraph_name << ")).data()";
        ss << ", ";
        ss << "esb_" << subgraph_name;
      }
    }
    return ss.str();
  }

  static std::string GenIrAttrsPassIn(const OpDescPtr &op, const ge::es::history::Signature &sig) {
    std::stringstream ss;
    for (const auto &attr : GetAllIrAttrsNamesAndTypeInOrder(op)) {
      const std::string attr_name = ResolveAttrParamName(op, sig, attr.name);
      ss << ", ";
      if (attr.type_info.is_list_type) {
        if (strcmp(attr.type_info.av_type, "VT_LIST_BOOL") == 0) {
          ss << "static_cast<const bool *>(static_cast<const void *>(" << attr_name
              << ".data())), static_cast<int64_t>(" << attr_name << ".size())";
        } else if (strcmp(attr.type_info.av_type, "VT_LIST_LIST_INT") == 0) {
          ss << "ListListTypeToPtrAndCounts<int64_t>(" << attr_name << ").first.data(), static_cast<int64_t>("
              << attr_name << ".size()), "
              << "ListListTypeToPtrAndCounts<int64_t>(" << attr_name << ").second.data()";
        } else if (strcmp(attr.type_info.av_type, "VT_LIST_DATA_TYPE") == 0) {
          ss << "DataTypesToEsCDataTypes(" << attr_name << ").data(), static_cast<int64_t>(" << attr_name << ".size())";
        } else if (strcmp(attr.type_info.av_type, "VT_LIST_STRING") == 0) {
          ss << "const_cast<const char **>(" << attr_name << ".data()), static_cast<int64_t>(" << attr_name << ".size())";
        } else {
          ss << attr_name << ".data(), static_cast<int64_t>(" << attr_name << ".size())";
        }
      } else if (strcmp(attr.type_info.av_type, "VT_DATA_TYPE") == 0) {
        ss << "static_cast<C_DataType>(" << attr_name << ")";
      } else if (strcmp(attr.type_info.av_type, "VT_TENSOR") == 0)  {
        ss << "static_cast<EsCTensor *>(static_cast<void *>(" + attr_name + ".release()))";
      } else {
        ss << attr_name;
      }
    }
    return ss.str();
  }

  static std::string GetSubgraphArgDefIfNeed(const OpDescPtr &op, const ge::es::history::Signature &sig) {
    std::stringstream ss;
    for (const auto &ir_subgraph : op->GetOrderedSubgraphIrNames()) {
      if (ir_subgraph.second == kDynamic) {
        const auto *subgraph_param = FindSubgraphParam(op, sig, ir_subgraph.first, ir_subgraph.second);
        const std::string subgraph_name = subgraph_param == nullptr
                                          ? SubgraphName(ir_subgraph.first)
                                          : NormalizeParamName(op, *subgraph_param);
        ss << "  auto esb_" << subgraph_name << "= static_cast<int64_t>("
            << subgraph_name << ".size());" << std::endl;
      }
    }
    return ss.str();
  }

  static void GenOutputStructIfNeeded(const OpDescPtr &op, std::stringstream &hss) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        break;
      case OutputType::kDynamicOutput:
        if (op->GetIrOutputs().size() > 1) {
          hss << GenCppOutputStructDef(op) << std::endl;
        }
        break;
      case OutputType::kMultiOutput:
        hss << GenCppOutputStructDef(op) << std::endl;
        break;
      default:
        throw std::runtime_error("Invalid output type");
    }
  }


  static void GenSignature(const OpDescPtr &op, const ge::es::history::Signature &sig, std::stringstream &hss) {
    if (sig.is_deleted) {
      GenGuardSignature(op, sig, hss);
      return;
    }
    GenReturnType(op, hss);
    hss << op->GetTypePtr() << "(" << SignatureParamsToString(op, sig) << ")";
    GenFuncBody(op, sig, hss);
  }
  static void GenPassInputs(const OpDescPtr &op, const ge::es::history::Signature &sig, std::stringstream &hss) {
    bool first = true;
    for (const auto &in : op->GetIrInputs()) {
      if (first) {
        first = false;
      } else {
        hss << ", ";
      }
      const auto *input_param = FindInputParam(sig, in.first);
      const bool has_input_param = input_param != nullptr;
      const std::string input_name = has_input_param ? NormalizeParamName(op, *input_param) : InName(in.first);
      if (in.second == kIrInputRequired || in.second == kIrInputOptional) {
        if (!has_input_param) {
          hss << "nullptr";
          continue;
        }
        if (UseTensorLikeInSignature(sig, in.first)) {
          hss << input_name << ".ToTensorHolder(owner_graph_builder).GetCTensorHolder()";
        } else {
          hss << input_name << ".GetCTensorHolder()";
        }
      } else {
        if (!has_input_param) {
          hss << "nullptr, 0";
        } else {
          hss << "esb_" + input_name << ".data(), static_cast<int64_t>(esb_" + input_name << ".size())";
        }
      }
    }
    if (const auto *owner_ref = FindOwnerBuilderRefParam(sig); owner_ref != nullptr) {
      if (!first) {
        hss << ", ";
      }
      hss << NormalizeParamName(op, *owner_ref) << ".GetCGraphBuilder()";
    } else if (const auto *owner_ptr = FindOwnerBuilderPtrParam(sig); owner_ptr != nullptr) {
      if (!first) {
        hss << ", ";
      }
      const std::string owner_name = NormalizeParamName(op, *owner_ptr);
      hss << owner_name << " == nullptr ? nullptr : " << owner_name << "->GetCGraphBuilder()";
    }

    for (const auto &ir_out : op->GetIrOutputs()) {
      if (ir_out.second == kIrOutputDynamic) {
        const auto *dynamic_output_param = FindDynamicOutputParam(op, sig, ir_out.first);
        hss << ", ";
        if (dynamic_output_param == nullptr) {
          hss << OutName(ir_out.first, op) << "_num";
        } else {
          hss << NormalizeParamName(op, *dynamic_output_param);
        }
      }
    }

    hss << GenSubgraphPassIn(op, sig);
    hss << GenIrAttrsPassIn(op, sig);
  }

  static bool GenDynamicOutputReturnIfNeeded(const OpDescPtr &op, std::stringstream &hss) {
    std::stringstream dyn_ret_ss;
    dyn_ret_ss << "  return {";
    bool first = true;
    for (const auto &ir_out : op->GetIrOutputs()) {
      if (first) {
        first = false;
      } else {
        dyn_ret_ss << ", ";
      }
      if (ir_out.second == kIrOutputDynamic) { // output is a dynamic output
        hss << "  std::vector<EsTensorHolder> " << OutName(ir_out.first, op) << "_dynamic_outs;" << std::endl;
        hss << "  " << OutName(ir_out.first, op) << "_dynamic_outs" << ".reserve(out." << OutName(ir_out.first, op) <<"_num);" << std::endl;
        hss << "  for (int64_t dyn_idx = 0; dyn_idx < out." << OutName(ir_out.first, op) << "_num; ++dyn_idx) {" << std::endl;
        hss << "    " << OutName(ir_out.first, op) << "_dynamic_outs" << ".emplace_back(out."<< OutName(ir_out.first, op) << "[dyn_idx]);" << std::endl;
        hss << "  }" << std::endl;
        dyn_ret_ss << OutName(ir_out.first, op) << "_dynamic_outs";
      } else { // output is not a dynamic output
        dyn_ret_ss<< "out." << OutName(ir_out.first, op);
      }
    }
    dyn_ret_ss << "};" << std::endl;
    hss << dyn_ret_ss.str();

    return true;
  }

  static void GenFuncBody(const OpDescPtr &op, const ge::es::history::Signature &sig, std::stringstream &hss) {
    hss << " {" << std::endl;
    GenResolveBuilderForTensorLike(op, sig, hss);
    for (const auto &in : op->GetIrInputs()) {
      if (in.second == kIrInputDynamic) {
        if (!HasInputInSignature(sig, in.first)) {
          continue;
        }
        const auto *input_param = FindInputParam(sig, in.first);
        const std::string input_name = input_param == nullptr ? InName(in.first) : NormalizeParamName(op, *input_param);
        hss << "  auto esb_" << input_name << " = TensorsToEsCTensorHolders(" << input_name << ");"
            << std::endl;
      }
    }
    hss << GetSubgraphArgDefIfNeed(op, sig);
    hss << "  auto out = " << CGenerator::FuncName(op->GetType()) << "(";
    GenPassInputs(op, sig, hss);
    hss << ");" << std::endl;

    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        hss << "  return out;" << std::endl;
        break;
      case OutputType::kDynamicOutput:
        GenDynamicOutputReturnIfNeeded(op, hss);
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
          hss << "out." << OutName(ir_out.first, op);
        }
        hss << "};" << std::endl;
        break;
      }
      default:
        throw std::runtime_error("Invalid output type");
    }

    hss << "}" << std::endl;
  }

  static std::string ParamTypeName(const ge::es::history::Param &param) {
    using ge::es::history::ParamCxxKind;
    switch (param.kind) {
      case ParamCxxKind::kEsTensorLikeRef:
        return "const EsTensorLike &";
      case ParamCxxKind::kTensorHolderRef:
        return "const EsTensorHolder &";
      case ParamCxxKind::kTensorHoldersVecRef:
        return "const std::vector<EsTensorHolder> &";
      case ParamCxxKind::kDataType:
        return "ge::DataType";
      case ParamCxxKind::kTensorUniquePtr:
        return "std::unique_ptr<ge::Tensor>";
      case ParamCxxKind::kListIntRef:
        return "const std::vector<int64_t> &";
      case ParamCxxKind::kListFloatRef:
        return "const std::vector<float> &";
      case ParamCxxKind::kListBoolRef:
        return "const std::vector<uint8_t> &";
      case ParamCxxKind::kListTypeRef:
        return "const std::vector<ge::DataType> &";
      case ParamCxxKind::kListListIntRef:
        return "const std::vector<std::vector<int64_t>> &";
      case ParamCxxKind::kListStringRef:
        return "const std::vector<const char *> &";
      case ParamCxxKind::kGraphUniquePtr:
        return "std::unique_ptr<ge::Graph>";
      case ParamCxxKind::kGraphsVec:
        return "std::vector<std::unique_ptr<ge::Graph>>";
      case ParamCxxKind::kGraphBuilderRef:
        return "const EsGraphBuilder &";
      case ParamCxxKind::kGraphBuilderPtr:
        return "const EsGraphBuilder *";
      case ParamCxxKind::kInt64:
        return "int64_t";
      case ParamCxxKind::kFloat:
        return "float";
      case ParamCxxKind::kBool:
        return "bool";
      case ParamCxxKind::kCString:
        return "const char *";
      case ParamCxxKind::kNullptrT:
        return "std::nullptr_t";
      default:
        return "std::nullptr_t";
    }
  }

  static std::string NormalizeParamName(const OpDescPtr &op, const ge::es::history::Param &param) {
    using ge::es::history::ParamCxxKind;
    if (IsInputParamKind(param.kind)) {
      return InName(param.name);
    }
    if (IsSubgraphParamKind(param.kind)) {
      return SubgraphName(param.name);
    }
    for (const auto &attr : GetAllIrAttrsNamesAndTypeInOrder(op)) {
      if (attr.name == param.name) {
        return AttrName(param.name, op);
      }
    }
    return param.name;
  }

  static std::string SignatureParamsToString(const OpDescPtr &op, const ge::es::history::Signature &sig) {
    std::stringstream ss;
    bool first = true;
    for (const auto &param : sig.params) {
      if (first) {
        first = false;
      } else {
        ss << ", ";
      }
      ss << ParamTypeName(param) << " " << NormalizeParamName(op, param);
      if (param.has_default && !param.default_expr.empty()) {
        ss << param.default_expr;
      }
    }
    return ss.str();
  }

  static void GenReturnType(const OpDescPtr &op, std::stringstream &hss) {
    switch (GetOutputType(op)) {
      case OutputType::kNoOutput:
      case OutputType::kOneOutput:
        hss << "inline EsTensorHolder ";
        break;
      case OutputType::kDynamicOutput:
        hss << GetCppDynamicOutputDef(op);
        break;
      case OutputType::kMultiOutput:
        hss << "inline " << CppOutputStructName(op) << " ";
        break;
      default:
        throw std::runtime_error("Invalid output type");
    }
  }

  static void GenGuardSignature(const OpDescPtr &op, const ge::es::history::Signature &sig,
                                std::stringstream &hss) {
    if (sig.is_deprecated) {
      if (!sig.deprecate_msg.empty()) {
        hss << "[[deprecated(\"" << sig.deprecate_msg << "\")]] ";
      } else {
        hss << "[[deprecated]] ";
      }
    }
    GenReturnType(op, hss);
    hss << op->GetTypePtr() << "(" << SignatureParamsToString(op, sig) << ") = delete;" << std::endl;
  }

  static void GenResolveBuilderForTensorLike(const OpDescPtr &op, const ge::es::history::Signature &sig,
                                              std::stringstream &hss) {
    if (!HasTensorLikeParam(sig)) {
      return;
    }
    hss << "  auto *owner_graph_builder = ResolveBuilder(";
    bool first = true;
    for (const auto &param : sig.params) {
      if (!IsInputParamKind(param.kind)) {
        continue;
      }
      if (first) {
        first = false;
      } else {
        hss << ", ";
      }
      hss << NormalizeParamName(op, param);
    }
    if (const auto *owner_builder_ptr = FindOwnerBuilderPtrParam(sig); owner_builder_ptr != nullptr) {
      hss << ", " << NormalizeParamName(op, *owner_builder_ptr);
    }
    hss << ");" << std::endl;
    hss << "  ES_ASSERT_NOTNULL(owner_graph_builder, "
            "\"Failed to resolve owner builder: please ensure at least one input tensor "
            "or an explicit owner_builder is provided when supported.\");" << std::endl;
  }
  static bool IsInputParamKind(const ge::es::history::ParamCxxKind kind) {
    using ge::es::history::ParamCxxKind;
    return kind == ParamCxxKind::kEsTensorLikeRef || kind == ParamCxxKind::kTensorHolderRef ||
            kind == ParamCxxKind::kTensorHoldersVecRef || kind == ParamCxxKind::kNullptrT;
  }
  static bool IsSubgraphParamKind(const ge::es::history::ParamCxxKind kind) {
    using ge::es::history::ParamCxxKind;
    return kind == ParamCxxKind::kGraphUniquePtr || kind == ParamCxxKind::kGraphsVec;
  }
  static bool IsOwnerBuilderRefKind(const ge::es::history::ParamCxxKind kind) {
    return kind == ge::es::history::ParamCxxKind::kGraphBuilderRef;
  }
  static bool IsOwnerBuilderPtrKind(const ge::es::history::ParamCxxKind kind) {
    return kind == ge::es::history::ParamCxxKind::kGraphBuilderPtr;
  }
  static bool IsAttrCandidateParamKind(const ge::es::history::ParamCxxKind kind) {
    return !IsInputParamKind(kind) && !IsSubgraphParamKind(kind) &&
            !IsOwnerBuilderRefKind(kind) && !IsOwnerBuilderPtrKind(kind);
  }
  static const ge::es::history::Param *FindInputParam(const ge::es::history::Signature &sig,
                                                      const std::string &name) {
    for (const auto &param : sig.params) {
      if (param.name == name && IsInputParamKind(param.kind)) {
        return &param;
      }
    }
    return nullptr;
  }
  static const ge::es::history::Param *FindOwnerBuilderRefParam(const ge::es::history::Signature &sig) {
    for (const auto &param : sig.params) {
      if (IsOwnerBuilderRefKind(param.kind)) {
        return &param;
      }
    }
    return nullptr;
  }
  static const ge::es::history::Param *FindOwnerBuilderPtrParam(const ge::es::history::Signature &sig) {
    for (const auto &param : sig.params) {
      if (IsOwnerBuilderPtrKind(param.kind)) {
        return &param;
      }
    }
    return nullptr;
  }
  static std::string LegacyDynamicOutputParamName(const OpDescPtr &op, const std::string &output_name) {
    bool dup_input_name = false;
    for (const auto &input : op->GetIrInputs()) {
      if (input.first == output_name) {
        dup_input_name = true;
        break;
      }
    }
    std::string base = output_name;
    if (dup_input_name) {
      base = "ref_" + output_name;
    }
    return base + "_num";
  }
  static std::string CanonicalDynamicOutputParamName(const OpDescPtr &op, const std::string &output_name) {
    return OutName(output_name, op) + "_num";
  }
  static bool IsAttrParamName(const OpDescPtr &op, const std::string &param_name) {
    for (const auto &attr : GetAllIrAttrsNamesAndTypeInOrder(op)) {
      if (param_name == attr.name || param_name == AttrName(attr.name, op)) {
        return true;
      }
    }
    return false;
  }
  static const ge::es::history::Param *FindDynamicOutputParam(const ge::es::history::Signature &sig,
                                                              const std::string &dynamic_output_param_name) {
    for (const auto &param : sig.params) {
      if (param.kind != ge::es::history::ParamCxxKind::kInt64) {
        continue;
      }
      if (param.name == dynamic_output_param_name) {
        return &param;
      }
    }
    return nullptr;
  }
  static const ge::es::history::Param *FindDynamicOutputParam(const OpDescPtr &op,
                                                              const ge::es::history::Signature &sig,
                                                              const std::string &output_name) {
    const std::string canonical_name = CanonicalDynamicOutputParamName(op, output_name);
    if (const auto *param = FindDynamicOutputParam(sig, canonical_name); param != nullptr) {
      return param;
    }
    const std::string legacy_name = LegacyDynamicOutputParamName(op, output_name);
    if (legacy_name == canonical_name) {
      // continue to fallback path.
    } else if (const auto *legacy_param = FindDynamicOutputParam(sig, legacy_name); legacy_param != nullptr) {
      return legacy_param;
    }
    size_t dynamic_output_index = 0U;
    bool found_output = false;
    for (const auto &ir_out : op->GetIrOutputs()) {
      if (ir_out.second != kIrOutputDynamic) {
        continue;
      }
      if (ir_out.first == output_name) {
        found_output = true;
        break;
      }
      ++dynamic_output_index;
    }
    if (!found_output) {
      return nullptr;
    }
    size_t candidate_index = 0U;
    for (const auto &param : sig.params) {
      if (param.kind != ge::es::history::ParamCxxKind::kInt64 || IsAttrParamName(op, param.name)) {
        continue;
      }
      if (candidate_index == dynamic_output_index) {
        return &param;
      }
      ++candidate_index;
    }
    return nullptr;
  }
  static const ge::es::history::Param *FindSubgraphParam(const ge::es::history::Signature &sig,
                                                          const std::string &subgraph_name,
                                                          const SubgraphType subgraph_type) {
    using ge::es::history::ParamCxxKind;
    const ParamCxxKind target_kind = (subgraph_type == kStatic) ? ParamCxxKind::kGraphUniquePtr
                                                                  : ParamCxxKind::kGraphsVec;
    const std::string canonical_name = SubgraphName(subgraph_name);
    for (const auto &param : sig.params) {
      if (param.kind != target_kind) {
        continue;
      }
      if (param.name == canonical_name || param.name == subgraph_name) {
        return &param;
      }
    }
    return nullptr;
  }
  static const ge::es::history::Param *FindSubgraphParam(const OpDescPtr &op,
                                                          const ge::es::history::Signature &sig,
                                                          const std::string &subgraph_name,
                                                          const SubgraphType subgraph_type) {
    if (const auto *param = FindSubgraphParam(sig, subgraph_name, subgraph_type); param != nullptr) {
      return param;
    }
    using ge::es::history::ParamCxxKind;
    const ParamCxxKind target_kind = (subgraph_type == kStatic) ? ParamCxxKind::kGraphUniquePtr
                                                                  : ParamCxxKind::kGraphsVec;
    size_t subgraph_index = 0U;
    bool found_subgraph = false;
    for (const auto &ir_subgraph : op->GetOrderedSubgraphIrNames()) {
      if (ir_subgraph.second != subgraph_type) {
        continue;
      }
      if (ir_subgraph.first == subgraph_name) {
        found_subgraph = true;
        break;
      }
      ++subgraph_index;
    }
    if (!found_subgraph) {
      return nullptr;
    }
    size_t candidate_index = 0U;
    for (const auto &param : sig.params) {
      if (param.kind != target_kind) {
        continue;
      }
      if (candidate_index == subgraph_index) {
        return &param;
      }
      ++candidate_index;
    }
    return nullptr;
  }
  static std::string ResolveAttrParamName(const OpDescPtr &op, const ge::es::history::Signature &sig,
                                          const std::string &attr_name) {
    const std::string normalized_attr_name = AttrName(attr_name, op);
    for (const auto &param : sig.params) {
      if (!IsAttrCandidateParamKind(param.kind)) {
        continue;
      }
      if (param.name == attr_name || param.name == normalized_attr_name) {
        return NormalizeParamName(op, param);
      }
    }
    for (const auto &param : sig.params) {
      if (!IsAttrCandidateParamKind(param.kind)) {
        continue;
      }
      if (NormalizeParamName(op, param) == normalized_attr_name) {
        return NormalizeParamName(op, param);
      }
    }
    return normalized_attr_name;
  }
  static bool HasTensorLikeParam(const ge::es::history::Signature &sig) {
    for (const auto &param : sig.params) {
      if (param.kind == ge::es::history::ParamCxxKind::kEsTensorLikeRef) {
        return true;
      }
    }
    return false;
  }
  static bool UseTensorLikeInSignature(const ge::es::history::Signature &sig, const std::string &name) {
    for (const auto &param : sig.params) {
      if (param.name == name) {
        return param.kind == ge::es::history::ParamCxxKind::kEsTensorLikeRef;
      }
    }
    return false;
  }
  static bool HasInputInSignature(const ge::es::history::Signature &sig, const std::string &name) {
    return FindInputParam(sig, name) != nullptr;
  }
  static bool HasTensorLikeSignature(const std::vector<ge::es::history::Signature> &sigs) {
    for (const auto &sig : sigs) {
      if (HasTensorLikeParam(sig)) {
        return true;
      }
    }
    return false;
  }
  private:
  std::stringstream hss_;
  std::unordered_map<std::string, std::stringstream> op_type_to_hss_;
  std::string module_name_{};
  std::string h_guard_prefix_{};
  std::string history_registry_{};
 	std::string release_version_{};
};
}  // namespace es
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_CPP_GENERATOR_H_
