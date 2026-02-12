/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "overload_planner.h"

#include <sstream>
#include <nlohmann/json.hpp>

namespace ge {
namespace es {
namespace history {
namespace {
std::string JoinStrings(const std::vector<std::string> &items) {
  std::stringstream ss;
  bool first = true;
  for (const auto &item : items) {
    if (first) {
      first = false;
    } else {
      ss << ", ";
    }
    ss << item;
  }
  return ss.str();
}

template <typename T>
std::string JoinNumbers(const std::vector<T> &items) {
  std::stringstream ss;
  bool first = true;
  for (const auto &item : items) {
    if (first) {
      first = false;
    } else {
      ss << ", ";
    }
    ss << std::to_string(item);
  }
  return ss.str();
}

std::string JoinBools(const std::vector<bool> &items) {
  std::stringstream ss;
  bool first = true;
  for (const auto item : items) {
    if (first) {
      first = false;
    } else {
      ss << ", ";
    }
    ss << (item ? "true" : "false");
  }
  return ss.str();
}

std::string DefaultExprFromJson(const std::string &av_type, const std::string &json_value) {
  if (json_value.empty()) {
    return "";
  }
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json_value);
  } catch (...) {
    return "";
  }

  if (av_type == "Int") {
    return "=" + std::to_string(j.get<int64_t>());
  }
  if (av_type == "Float") {
    return "=" + std::to_string(j.get<double>());
  }
  if (av_type == "Bool") {
    return std::string("=") + (j.get<bool>() ? "true" : "false");
  }
  if (av_type == "String") {
    return "=\"" + j.get<std::string>() + "\"";
  }
  if (av_type == "Type") {
    return "=ge::" + j.get<std::string>();
  }
  if (av_type == "Tensor") {
    if (j.is_string() && j.get<std::string>() == "Tensor()") {
      return "=EsMakeUnique<ge::Tensor>(ge::Tensor())";
    }
    return "";
  }
  if (av_type == "ListInt") {
    const auto values = j.get<std::vector<int64_t>>();
    return "={" + JoinNumbers(values) + "}";
  }
  if (av_type == "ListFloat") {
    const auto values = j.get<std::vector<double>>();
    return "={" + JoinNumbers(values) + "}";
  }
  if (av_type == "ListBool") {
    const auto values = j.get<std::vector<bool>>();
    return "={" + JoinBools(values) + "}";
  }
  if (av_type == "ListType") {
    std::vector<std::string> values;
    for (const auto &v : j.get<std::vector<std::string>>()) {
      values.emplace_back("ge::" + v);
    }
    return "={" + JoinStrings(values) + "}";
  }
  if (av_type == "ListListInt") {
    std::vector<std::string> groups;
    for (const auto &inner : j.get<std::vector<std::vector<int64_t>>>()) {
      groups.emplace_back("{" + JoinNumbers(inner) + "}");
    }
    return "={" + JoinStrings(groups) + "}";
  }
  if (av_type == "ListString") {
    std::vector<std::string> values;
    for (const auto &v : j.get<std::vector<std::string>>()) {
      values.emplace_back("\"" + v + "\"");
    }
    return "={" + JoinStrings(values) + "}";
  }
  return "";
}
}  // namespace
OverloadPlan OverloadPlanner::Plan(const IrOpProto &current, const HistoryContext &history) const {
  OverloadPlan plan;
  if (history.proto_chain.empty()) {
    plan.signatures.emplace_back(BuildA0Signature(current, &plan.warnings));
    return plan;
  }

  const auto &latest = history.proto_chain.back();
  std::vector<std::string> new_inputs;
  if (!CanSafeMerge(current, latest, new_inputs)) {
    plan.warnings.emplace_back("fallback_to_a0");
  }
  plan.signatures.emplace_back(BuildA0Signature(current, &plan.warnings));
  return plan;
}

bool OverloadPlanner::CanSafeMerge(const IrOpProto &current, const IrOpProto &latest,
                                   std::vector<std::string> &new_inputs) const {
  if (current.inputs.size() < latest.inputs.size()) {
    return false;
  }
  for (size_t i = 0U; i < latest.inputs.size(); ++i) {
    if (current.inputs[i].name != latest.inputs[i].name ||
        current.inputs[i].type != latest.inputs[i].type) {
      return false;
    }
  }
  for (size_t i = latest.inputs.size(); i < current.inputs.size(); ++i) {
    if (current.inputs[i].type != kIrInputOptional) {
      return false;
    }
    new_inputs.emplace_back(current.inputs[i].name);
  }

  if (current.attrs.size() < latest.attrs.size()) {
    return false;
  }
  for (size_t i = 0U; i < latest.attrs.size(); ++i) {
    if (current.attrs[i].name != latest.attrs[i].name ||
        current.attrs[i].av_type != latest.attrs[i].av_type ||
        current.attrs[i].required != latest.attrs[i].required) {
      return false;
    }
  }
  for (size_t i = latest.attrs.size(); i < current.attrs.size(); ++i) {
    if (current.attrs[i].required) {
      return false;
    }
  }
  return true;
}

Signature OverloadPlanner::BuildA0Signature(const IrOpProto &current, std::vector<std::string> *warnings) const {
  Signature sig;
  AppendInputParams(current, sig);
  AppendDynamicOutputParams(current, sig);
  AppendSubgraphParams(current, sig);
  AppendOwnerBuilderParam(current, sig);
  AppendAttrParams(current, sig, warnings);
  return sig;
}

Signature OverloadPlanner::BuildNullptrGuardSignature(const Signature &sig, int new_input_index) const {
  Signature guard = sig;
  guard.is_deleted = true;
  guard.is_deprecated = true;
  guard.deprecate_msg = "nullptr is not allowed";
  if (new_input_index >= 0 && static_cast<size_t>(new_input_index) < guard.params.size()) {
    guard.params[new_input_index].kind = ParamCxxKind::kNullptrT;
    guard.params[new_input_index].name = "nullptr_guard";
    guard.params[new_input_index].has_default = false;
    guard.params[new_input_index].default_expr.clear();
  } else {
    guard.params.clear();
    guard.params.push_back({ParamCxxKind::kNullptrT, "nullptr_guard", false, ""});
  }
  return guard;
}

void OverloadPlanner::AppendInputParams(const IrOpProto &current, Signature &sig) const {
  const bool use_tensor_like = UseTensorLikeInputs(current);
  const bool allow_default = AllowInputDefault(current);
  for (const auto &input : current.inputs) {
    Param param;
    if (input.type == kIrInputDynamic) {
      param.kind = ParamCxxKind::kTensorHoldersVecRef;
      param.name = input.name;
    } else {
      param.kind = use_tensor_like ? ParamCxxKind::kEsTensorLikeRef : ParamCxxKind::kTensorHolderRef;
      param.name = input.name;
      if (allow_default && input.type == kIrInputOptional) {
        param.has_default = true;
        param.default_expr = "=nullptr";
      }
    }
    sig.params.emplace_back(std::move(param));
  }
}

void OverloadPlanner::AppendDynamicOutputParams(const IrOpProto &current, Signature &sig) const {
  for (const auto &output : current.outputs) {
    if (output.type != kIrOutputDynamic) {
      continue;
    }
    Param param;
    param.kind = ParamCxxKind::kInt64;
    param.name = DynamicOutputParamName(current, output.name);
    sig.params.emplace_back(std::move(param));
  }
}

void OverloadPlanner::AppendSubgraphParams(const IrOpProto &current, Signature &sig) const {
  for (const auto &subgraph : current.subgraphs) {
    Param param;
    if (subgraph.type == kStatic) {
      param.kind = ParamCxxKind::kGraphUniquePtr;
    } else {
      param.kind = ParamCxxKind::kGraphsVec;
    }
    param.name = subgraph.name;
    sig.params.emplace_back(std::move(param));
  }
}

void OverloadPlanner::AppendOwnerBuilderParam(const IrOpProto &current, Signature &sig) const {
  if (current.inputs.empty()) {
    Param param;
    param.kind = ParamCxxKind::kGraphBuilderRef;
    param.name = "owner_builder";
    sig.params.emplace_back(std::move(param));
    return;
  }
  if (!UseTensorLikeInputs(current)) {
    return;
  }
  bool all_optional = true;
  for (const auto &in : current.inputs) {
    if (in.type == kIrInputRequired || in.type == kIrInputDynamic) {
      all_optional = false;
      break;
    }
  }
  if (!all_optional) {
    return;
  }
  Param param;
  param.kind = ParamCxxKind::kGraphBuilderPtr;
  param.name = "owner_builder";
  if (AllowInputDefault(current)) {
    param.has_default = true;
    param.default_expr = "=nullptr";
  }
  sig.params.emplace_back(std::move(param));
}

void OverloadPlanner::AppendAttrParams(const IrOpProto &current,
                                       Signature &sig,
                                       std::vector<std::string> *warnings) const {
  std::list<Param> required_params;
  std::list<Param> optional_params;
  for (const auto &attr: current.attrs) {
    bool supported = true;
    Param param;
    param.kind = AttrTypeToParamKind(attr.av_type, supported);
    if (!supported && warnings != nullptr) {
      std::stringstream ss;
      ss << "unsupported_attr_type:" << attr.av_type;
      warnings->emplace_back(ss.str());
    }
    param.name = attr.name;
    if (!attr.required) {
      const auto default_expr = DefaultExprFromJson(attr.av_type, attr.default_value);
      if (!default_expr.empty()) {
        param.has_default = true;
        param.default_expr = default_expr;
      }
      optional_params.emplace_back(std::move(param));
      continue;
    }
    required_params.emplace_back(std::move(param));
  }
  sig.params.insert(sig.params.end(), required_params.begin(), required_params.end());
  sig.params.insert(sig.params.end(), optional_params.begin(), optional_params.end());
}

ParamCxxKind OverloadPlanner::AttrTypeToParamKind(const std::string &av_type, bool &supported) const {
  supported = true;
  if (av_type == "Int") {
    return ParamCxxKind::kInt64;
  }
  if (av_type == "Float") {
    return ParamCxxKind::kFloat;
  }
  if (av_type == "Bool") {
    return ParamCxxKind::kBool;
  }
  if (av_type == "String") {
    return ParamCxxKind::kCString;
  }
  if (av_type == "Type") {
    return ParamCxxKind::kDataType;
  }
  if (av_type == "Tensor") {
    return ParamCxxKind::kTensorUniquePtr;
  }
  if (av_type == "ListInt") {
    return ParamCxxKind::kListIntRef;
  }
  if (av_type == "ListFloat") {
    return ParamCxxKind::kListFloatRef;
  }
  if (av_type == "ListBool") {
    return ParamCxxKind::kListBoolRef;
  }
  if (av_type == "ListType") {
    return ParamCxxKind::kListTypeRef;
  }
  if (av_type == "ListListInt") {
    return ParamCxxKind::kListListIntRef;
  }
  if (av_type == "ListString") {
    return ParamCxxKind::kListStringRef;
  }
  supported = false;
  return ParamCxxKind::kNullptrT;
}

bool OverloadPlanner::UseTensorLikeInputs(const IrOpProto &current) const {
  if (current.inputs.empty()) {
    return false;
  }
  bool all_optional = true;
  for (const auto &in : current.inputs) {
    if (in.type == kIrInputRequired || in.type == kIrInputDynamic) {
      all_optional = false;
      break;
    }
  }
  if (all_optional) {
    return true;
  }
  if (current.inputs.size() <= 1) {
    return false;
  }
  for (const auto &in : current.inputs) {
    if (in.type == kIrInputRequired || in.type == kIrInputOptional) {
      return true;
    }
  }
  return false;
}

bool OverloadPlanner::AllowInputDefault(const IrOpProto &current) const {
  for (const auto &attr : current.attrs) {
    if (attr.required) {
      return false;
    }
  }
  for (const auto &out : current.outputs) {
    if (out.type == kIrOutputDynamic) {
      return false;
    }
  }
  return true;
}

bool OverloadPlanner::IsInputNameDuplicated(const IrOpProto &current, const std::string &name) const {
  for (const auto &in : current.inputs) {
    if (in.name == name) {
      return true;
    }
  }
  return false;
}

std::string OverloadPlanner::DynamicOutputParamName(const IrOpProto &current, const std::string &output_name) const {
  std::string base = output_name;
  if (IsInputNameDuplicated(current, output_name)) {
    base = "ref_" + output_name;
  }
  return base + "_num";
}
}  // namespace history
}  // namespace es
}  // namespace ge
