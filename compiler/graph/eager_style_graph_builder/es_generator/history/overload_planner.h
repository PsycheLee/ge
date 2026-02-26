/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ES_GENERATOR_OVERLOAD_PLANNER_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ES_GENERATOR_OVERLOAD_PLANNER_H_

#include <string>
#include <vector>

#include "default_value_policy.h"
#include "history_registry_types.h"
#include "history_registry_interface.h"

namespace ge {
namespace es {
namespace history {
class OverloadPlanner {
 public:
  OverloadPlan Plan(const IrOpProto &current, const HistoryContext &history) const;

 private:
  bool CanSafeMerge(const IrOpProto &current, const IrOpProto &latest,
                    std::vector<std::string> &new_inputs) const;
  bool HasPotentialAmbiguity(const std::vector<Signature> &signatures) const;
  bool HasScalarLiteralAttrRisk(const IrOpProto &proto) const;
  Signature BuildA0Signature(const IrOpProto &current, std::vector<Warning> *warnings) const;
  std::vector<Signature> BuildTry0Signatures(const IrOpProto &current,
                                             const std::vector<std::string> &new_inputs,
                                             std::vector<Warning> *warnings) const;
  std::vector<Signature> BuildA1Signatures(const IrOpProto &current,
                                           const std::vector<std::string> &new_inputs,
                                           std::vector<Warning> *warnings,
                                           const std::vector<std::string> *force_required_inputs = nullptr) const;
  std::vector<Signature> BuildA2Signatures(const IrOpProto &current,
                                           const std::vector<std::string> &new_inputs,
                                           std::vector<Warning> *warnings,
                                           const std::vector<std::string> *force_required_inputs = nullptr) const;
  Signature BuildSignature(const IrOpProto &current,
                           const std::vector<std::string> *force_required_inputs,
                           const std::vector<std::string> *force_tensor_holder_inputs,
                           std::vector<Warning> *warnings) const;
  Signature BuildNullptrGuardSignature(const Signature &sig,
                                       const std::string &input_name,
                                       bool tensor_holder_mode) const;
  int FindInputParamIndex(const Signature &sig, const std::string &input_name) const;
  void AppendInputParams(const IrOpProto &current,
                         const DefaultValuePolicy &policy,
                         const std::vector<std::string> *force_tensor_holder_inputs,
                         Signature &sig) const;
  void AppendDynamicOutputParams(const IrOpProto &current, Signature &sig) const;
  void AppendSubgraphParams(const IrOpProto &current, Signature &sig) const;
  void AppendOwnerBuilderParam(const IrOpProto &current,
                               const DefaultValuePolicy &policy,
                               Signature &sig) const;
  void AppendAttrParams(const IrOpProto &current, Signature &sig, std::vector<Warning> *warnings) const;
  ParamCxxKind AttrTypeToParamKind(const std::string &av_type, bool &supported) const;
  bool UseTensorLikeInputs(const IrOpProto &current) const;
  bool IsInputNameDuplicated(const IrOpProto &current, const std::string &name) const;
  std::string DynamicOutputParamName(const IrOpProto &current, const std::string &output_name) const;
};
}  // namespace history
}  // namespace es
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_GRAPH_BUILDER_ES_GENERATOR_OVERLOAD_PLANNER_H_
