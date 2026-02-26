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

#include <algorithm>
#include <list>
#include <nlohmann/json.hpp>
#include <sstream>
#include <vector>

#include "ambiguity_checker.h"
#include "../utils.h"

namespace ge {
namespace es {
namespace history {
namespace {
bool ContainsName(const std::vector<std::string> *names, const std::string &name) {
  if (names == nullptr) {
    return false;
  }
  for (const auto &candidate: *names) {
    if (candidate == name) {
      return true;
    }
  }
  return false;
}

bool IsInputParamKind(const ParamCxxKind kind) {
  return kind == ParamCxxKind::kEsTensorLikeRef || kind == ParamCxxKind::kTensorHolderRef ||
      kind == ParamCxxKind::kTensorHoldersVecRef;
}

bool AreAllInputsOptional(const std::vector<IrInput> &inputs) {
  if (inputs.empty()) {
    return false;
  }
  return std::all_of(inputs.begin(),
                     inputs.end(),
                     [](const IrInput &input) {
                       return input.type == kIrInputOptional;
                     });
}

std::vector<std::string> CollectInputNames(const IrOpProto &proto) {
  std::vector<std::string> names;
  names.reserve(proto.inputs.size());
  for (const auto &input : proto.inputs) {
    names.emplace_back(input.name);
  }
  return names;
}

void EraseInputParamsByName(Signature &sig, const std::vector<std::string> &input_names) {
  sig.params.erase(std::remove_if(sig.params.begin(),
                                  sig.params.end(),
                                  [&input_names](const Param &param) {
                                    if (!IsInputParamKind(param.kind)) {
                                      return false;
                                    }
                                    for (const auto &name: input_names) {
                                      if (param.ir_name == name) {
                                        return true;
                                      }
                                    }
                                    return false;
                                  }),
                   sig.params.end());
}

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

std::string BuildWarningContext(const IrOpProto &current, const std::vector<std::string> &new_inputs) {
  std::string context;
  if (!current.op_type.empty()) {
    context = "op " + current.op_type;
  }
  if (new_inputs.empty()) {
    return context;
  }
  const std::string inputs = "new optional inputs [" + JoinStrings(new_inputs) + "]";
  if (context.empty()) {
    return inputs;
  }
  return context + ", " + inputs;
}

std::string BuildWarningDetail(const std::string &context, const std::string &reason) {
  if (reason.empty()) {
    return context;
  }
  if (context.empty()) {
    return reason;
  }
  return context + "; " + reason;
}

void AppendPlanWarning(std::vector<Warning> *warnings,
                       const WarningCode code,
                       const std::string &context,
                       const std::string &reason = "") {
  warnings->emplace_back(Warning{code, BuildWarningDetail(context, reason)});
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
  if (CanSafeMerge(current, latest, new_inputs)) {
    plan.signatures.emplace_back(BuildA0Signature(current, &plan.warnings));
    return plan;
  }
  const std::string warning_context = BuildWarningContext(current, new_inputs);

  if (new_inputs.empty()) {
    AppendPlanWarning(&plan.warnings,
                      WarningCode::kFallbackToA0,
                      warning_context,
                      "incompatible schema change without new optional inputs");
    plan.signatures.emplace_back(BuildA0Signature(current, &plan.warnings));
    return plan;
  }

  const auto try0_signatures = BuildTry0Signatures(current, new_inputs, &plan.warnings);
  if (!HasPotentialAmbiguity(try0_signatures)) {
    plan.signatures = try0_signatures;
    return plan;
  }
  AppendPlanWarning(&plan.warnings, WarningCode::kUpgradeToA1, warning_context);

  const auto force_required_inputs =
    AreAllInputsOptional(latest.inputs) ? CollectInputNames(current) : new_inputs;
  const auto a1_signatures = BuildA1Signatures(current, new_inputs, &plan.warnings, &force_required_inputs);
  if (!HasPotentialAmbiguity(a1_signatures)) {
    plan.signatures = a1_signatures;
    return plan;
  }
  AppendPlanWarning(&plan.warnings, WarningCode::kUpgradeToA2, warning_context);

  const auto a2_signatures = BuildA2Signatures(current, new_inputs, &plan.warnings, &force_required_inputs);
  if (!HasPotentialAmbiguity(a2_signatures)) {
    plan.signatures = a2_signatures;
    return plan;
  }

  AppendPlanWarning(&plan.warnings, WarningCode::kFallbackToA0, warning_context, "ambiguity remains after A2");
  plan.signatures.emplace_back(BuildA0Signature(current, &plan.warnings));
  return plan;
}

bool OverloadPlanner::CanSafeMerge(const IrOpProto &current, const IrOpProto &latest,
                                   std::vector<std::string> &new_inputs) const {
  new_inputs.clear();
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
      new_inputs.clear();
      return false;
    }
    new_inputs.emplace_back(current.inputs[i].name);
  }

  // For all-optional historical inputs, adding a new optional input shifts owner_builder
  // to a new argument position, which can break existing call sites.
  if (!new_inputs.empty() && AreAllInputsOptional(latest.inputs)) {
    return false;
  }

  if (current.attrs.size() < latest.attrs.size()) {
    return false;
  }
  for (size_t i = 0U; i < latest.attrs.size(); ++i) {
    if (current.attrs[i].name != latest.attrs[i].name ||
        current.attrs[i].av_type != latest.attrs[i].av_type ||
        current.attrs[i].required != latest.attrs[i].required) {
      new_inputs.clear();
      return false;
    }
  }
  for (size_t i = latest.attrs.size(); i < current.attrs.size(); ++i) {
    if (current.attrs[i].required) {
      new_inputs.clear();
      return false;
    }
  }
  // Keep legacy overload when new input is introduced on top of historical attribute slots.
  if (!new_inputs.empty() && !latest.attrs.empty()) {
    return false;
  }
  if (current.outputs.size() != latest.outputs.size()) {
    new_inputs.clear();
    return false;
  }
  for (size_t i = 0U; i < current.outputs.size(); ++i) {
    if (current.outputs[i].name != latest.outputs[i].name ||
        current.outputs[i].type != latest.outputs[i].type) {
      new_inputs.clear();
      return false;
    }
  }
  if (current.subgraphs.size() != latest.subgraphs.size()) {
    new_inputs.clear();
    return false;
  }
  for (size_t i = 0U; i < current.subgraphs.size(); ++i) {
    if (current.subgraphs[i].name != latest.subgraphs[i].name ||
        current.subgraphs[i].type != latest.subgraphs[i].type) {
      new_inputs.clear();
      return false;
    }
  }
  if (!new_inputs.empty() && HasScalarLiteralAttrRisk(current)) {
    return false;
  }
  return true;
}

bool OverloadPlanner::HasPotentialAmbiguity(const std::vector<Signature> &signatures) const {
  for (size_t i = 0U; i < signatures.size(); ++i) {
    if (signatures[i].is_deleted) {
      continue;
    }
    for (size_t j = i + 1U; j < signatures.size(); ++j) {
      if (signatures[j].is_deleted) {
        continue;
      }
      if (AmbiguityChecker::HasPotentialAmbiguityByTypicalArgs(signatures[i], signatures[j])) {
        return true;
      }
    }
  }
  return false;
}

bool OverloadPlanner::HasScalarLiteralAttrRisk(const IrOpProto &proto) const {
  for (const auto &attr : proto.attrs) {
    if (attr.required) {
      continue;
    }
    if (attr.av_type == "Int" || attr.av_type == "Float" || attr.av_type == "Bool") {
      return true;
    }
  }
  return false;
}

Signature OverloadPlanner::BuildA0Signature(const IrOpProto &current, std::vector<Warning> *warnings) const {
  return BuildSignature(current, nullptr, nullptr, warnings);
}

std::vector<Signature> OverloadPlanner::BuildTry0Signatures(const IrOpProto &current,
                                                            const std::vector<std::string> &new_inputs,
                                                            std::vector<Warning> *warnings) const {
  std::vector<Signature> signatures;
  auto v1 = BuildSignature(current, nullptr, nullptr, warnings);
  EraseInputParamsByName(v1, new_inputs);
  signatures.emplace_back(std::move(v1));
  signatures.emplace_back(BuildSignature(current, nullptr, nullptr, warnings));
  return signatures;
}

std::vector<Signature> OverloadPlanner::BuildA1Signatures(const IrOpProto &current,
                                                          const std::vector<std::string> &new_inputs,
                                                          std::vector<Warning> *warnings,
                                                          const std::vector<std::string> *force_required_inputs) const {
  std::vector<Signature> signatures;
  auto v1 = BuildSignature(current, nullptr, nullptr, warnings);
  EraseInputParamsByName(v1, new_inputs);
  signatures.emplace_back(std::move(v1));

  const auto *required_inputs = (force_required_inputs == nullptr) ? &new_inputs : force_required_inputs;
  const auto v2 = BuildSignature(current, required_inputs, nullptr, warnings);
  signatures.emplace_back(v2);
  for (const auto &name : new_inputs) {
    signatures.emplace_back(BuildNullptrGuardSignature(v2, name, false));
  }
  return signatures;
}

std::vector<Signature> OverloadPlanner::BuildA2Signatures(const IrOpProto &current,
                                                          const std::vector<std::string> &new_inputs,
                                                          std::vector<Warning> *warnings,
                                                          const std::vector<std::string> *force_required_inputs) const {
  std::vector<Signature> signatures;
  auto v1 = BuildSignature(current, nullptr, nullptr, warnings);
  EraseInputParamsByName(v1, new_inputs);
  signatures.emplace_back(std::move(v1));

  const auto *required_inputs = (force_required_inputs == nullptr) ? &new_inputs : force_required_inputs;
  const auto v2 = BuildSignature(current, required_inputs, &new_inputs, warnings);
  signatures.emplace_back(v2);
  for (const auto &name : new_inputs) {
    signatures.emplace_back(BuildNullptrGuardSignature(v2, name, true));
  }
  return signatures;
}

Signature OverloadPlanner::BuildSignature(const IrOpProto &current,
                                          const std::vector<std::string> *force_required_inputs,
                                          const std::vector<std::string> *force_tensor_holder_inputs,
                                          std::vector<Warning> *warnings) const {
  Signature sig;
  const auto policy = BuildDefaultValuePolicy(current, force_required_inputs);
  AppendInputParams(current, policy, force_tensor_holder_inputs, sig);
  AppendOwnerBuilderParam(current, policy, sig);
  AppendDynamicOutputParams(current, sig);
  AppendSubgraphParams(current, sig);
  AppendAttrParams(current, sig, warnings);
  return sig;
}

Signature OverloadPlanner::BuildNullptrGuardSignature(const Signature &sig,
                                                      const std::string &input_name,
                                                      bool tensor_holder_mode) const {
  Signature guard = sig;
  guard.is_deleted = true;
  guard.is_deprecated = true;
  if (tensor_holder_mode) {
    guard.deprecate_msg =
      "New input " + input_name + " uses TensorHolder for disambiguation. "
      "Use legacy overload when disconnected, or use CreateScalar/CreateVector/CreateConst for constants.";
  } else {
    guard.deprecate_msg =
      "New input " + input_name + " cannot use nullptr in this overload. "
      "Use the legacy overload when this input is disconnected.";
  }

  const int index = FindInputParamIndex(guard, input_name);
  if (index >= 0 && static_cast<size_t>(index) < guard.params.size()) {
    guard.params[index].kind = ParamCxxKind::kNullptrT;
    guard.params[index].role = ParamRole::kInput;
    guard.params[index].ir_name = input_name;
    guard.params[index].name = InName(input_name);
    guard.params[index].has_default = false;
    guard.params[index].default_expr.clear();
  } else {
    guard.params.clear();
    Param param;
    param.kind = ParamCxxKind::kNullptrT;
    param.role = ParamRole::kInput;
    param.ir_name = input_name;
    param.name = InName(input_name);
    guard.params.push_back(std::move(param));
  }
  return guard;
}

int OverloadPlanner::FindInputParamIndex(const Signature &sig, const std::string &input_name) const {
  for (size_t i = 0U; i < sig.params.size(); ++i) {
    if (sig.params[i].ir_name == input_name && IsInputParamKind(sig.params[i].kind)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

void OverloadPlanner::AppendInputParams(const IrOpProto &current, const DefaultValuePolicy &policy,
                                        const std::vector<std::string> *force_tensor_holder_inputs,
                                        Signature &sig) const {
  const bool use_tensor_like = UseTensorLikeInputs(current);
  for (const auto &input : current.inputs) {
    Param param;
    if (input.type == kIrInputDynamic) {
      param.kind = ParamCxxKind::kTensorHoldersVecRef;
      param.role = ParamRole::kInput;
      param.ir_name = input.name;
      param.name = InName(input.name);
    } else {
      const bool use_tensor_holder = ContainsName(force_tensor_holder_inputs, input.name);
      param.kind = use_tensor_holder ? ParamCxxKind::kTensorHolderRef :
                  (use_tensor_like ? ParamCxxKind::kEsTensorLikeRef : ParamCxxKind::kTensorHolderRef);
      param.role = ParamRole::kInput;
      param.ir_name = input.name;
      param.name = InName(input.name);
      if (input.type == kIrInputOptional && policy.HasInputDefault(input.name)) {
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
    param.role = ParamRole::kDynamicOutputNum;
    param.ir_name = output.name;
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
    param.role = ParamRole::kSubgraph;
    param.ir_name = subgraph.name;
    param.name = SubgraphName(subgraph.name);
    sig.params.emplace_back(std::move(param));
  }
}

void OverloadPlanner::AppendOwnerBuilderParam(const IrOpProto &current, const DefaultValuePolicy &policy,
                                              Signature &sig) const {
  if (current.inputs.empty()) {
    Param param;
    param.kind = ParamCxxKind::kGraphBuilderRef;
    param.role = ParamRole::kOwnerBuilder;
    param.ir_name = "owner_builder";
    param.name = "owner_builder";
    sig.params.emplace_back(std::move(param));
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
  param.role = ParamRole::kOwnerBuilder;
  param.ir_name = "owner_builder";
  param.name = "owner_builder";
  if (policy.HasAnyInputDefault()) {
    param.has_default = true;
    param.default_expr = "=nullptr";
  }
  sig.params.emplace_back(std::move(param));
}

void OverloadPlanner::AppendAttrParams(const IrOpProto &current,
                                       Signature &sig,
                                       std::vector<Warning> *warnings) const {
  std::list<Param> required_params;
  std::list<Param> optional_params;
  for (const auto &attr: current.attrs) {
    bool supported = true;
    Param param;
    param.kind = AttrTypeToParamKind(attr.av_type, supported);
    if (!supported && warnings != nullptr) {
      std::string detail = current.op_type.empty() ? "" : ("op " + current.op_type + ", ");
      detail += "attr '" + attr.name + "' type '" + attr.av_type + "'";
      warnings->emplace_back(Warning{WarningCode::kUnsupportedAttrType, detail});
    }
    param.role = ParamRole::kAttr;
    param.ir_name = attr.name;
    param.name = AttrName(attr.name, current.inputs);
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

// 支持input类型为TensorLike场景: 1、IrInputs都是可选 2、IrInputs个数大于1且不都是向量
bool OverloadPlanner::UseTensorLikeInputs(const IrOpProto &current) const {
  if (current.inputs.empty()) {
    return false;
  }
  if (std::all_of(current.inputs.begin(),
                  current.inputs.end(),
                  [](const auto &in) { return in.type == kIrInputOptional; })) {
    return true;
  }
  if (current.inputs.size() <= 1) {
    return false;
  }
  if (std::any_of(current.inputs.begin(),
                  current.inputs.end(),
                  [](const auto &in) { return in.type == kIrInputRequired || in.type == kIrInputOptional; })) {
    return true;
  }
  return false;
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
    base = "ref_" + InName(output_name);
  } else if (IsKeyword(output_name)) {
    base = "out_" + output_name;
  }
  return base + "_num";
}
}  // namespace history
}  // namespace es
}  // namespace ge
