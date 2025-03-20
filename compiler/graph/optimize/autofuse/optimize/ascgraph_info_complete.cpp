/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ascgraph_info_complete.h"
#include <map>
#include "ascir_ops.h"
#include "ascend_ir_def.h"
#include "symbolic.h"
#include "inc/graph/attribute_group/attr_group_shape_env.h"

using namespace ge::ascir_op;

namespace optimize {
namespace {
void CompleteDataApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeInvalid;
  node->attr.api.type = ge::ApiType::kAPITypeBuffer;
  node->attr.api.unit = ge::ComputeUnit::kUnitNone;
}

void CompleteLoadApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
}

void CompleteStoreApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeStore;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
}

void CompleteElewiseApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteBroadcastApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteReduceApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeReduce;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteConcatApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeConcat;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void DataInferOutput(ge::AscNodePtr &node) {
  (void)node;
}

void CastInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

void ElemwiseUniaryInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

void ElemwiseBinaryInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

void ElemwiseTernaryInferOutput(ge::AscNodePtr &node) {
  const uint32_t input_index = 1U;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[input_index].attr.dtype;
  node->outputs[0].attr.axis = node->inputs[input_index].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[input_index].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[input_index].attr.strides;
}

void CompareSelectInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = ge::DT_UINT8;
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

void ReduceInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

void BroadcastInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

void ConcatInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

void LoadInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

void StoreInferOutput(ge::AscNodePtr &node) {
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}
}  // namespace

using CompleteApiInfoFunc = std::function<void(ge::AscNodePtr &)>;
using InferOutInfoFunc = std::function<void(ge::AscNodePtr &)>;

struct Completer {
  CompleteApiInfoFunc complete_api_info;
  InferOutInfoFunc infer_output;
};

static const std::map<std::string, Completer> kOpTypeToCompleter = {
    {Workspace::Type, {&CompleteDataApiInfo, &DataInferOutput}},
    {Data::Type, {&CompleteDataApiInfo, &DataInferOutput}},
    {Scalar::Type, {&CompleteDataApiInfo, &DataInferOutput}},
    {Output::Type, {&CompleteDataApiInfo, &DataInferOutput}},
    {IndexExpr::Type, {&CompleteDataApiInfo, &DataInferOutput}},
    {Scalar::Type, {&CompleteDataApiInfo, &DataInferOutput}},

    {Load::Type, {&CompleteLoadApiInfo, &LoadInferOutput}},
    {Store::Type, {&CompleteStoreApiInfo, &StoreInferOutput}},

    {Sum::Type, {&CompleteReduceApiInfo, &ReduceInferOutput}},
    {Max::Type, {&CompleteReduceApiInfo, &ReduceInferOutput}},
    {Mean::Type, {&CompleteReduceApiInfo, &ReduceInferOutput}},
    {Min::Type, {&CompleteReduceApiInfo, &ReduceInferOutput}},
    {Prod::Type, {&CompleteReduceApiInfo, &ReduceInferOutput}},

    {Broadcast::Type, {&CompleteBroadcastApiInfo, &BroadcastInferOutput}},

    {Cast::Type, {&CompleteElewiseApiInfo, &CastInferOutput}},
    {Abs::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Neg::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Exp::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Sqrt::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Rsqrt::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Relu::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Reciprocal::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Erf::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Sign::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Tanh::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {Isnan::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {LogicalNot::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},
    {ZerosLike::Type, {&CompleteElewiseApiInfo, &ElemwiseUniaryInferOutput}},

    {Add::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {Sub::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {Mul::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {Div::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {TrueDiv::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {Minimum::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {Maximum::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {LogicalOr::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {LogicalAnd::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},

    {Ge::Type, {&CompleteElewiseApiInfo, &CompareSelectInferOutput}},
    {Eq::Type, {&CompleteElewiseApiInfo, &CompareSelectInferOutput}},
    {Ne::Type, {&CompleteElewiseApiInfo, &CompareSelectInferOutput}},
    {Gt::Type, {&CompleteElewiseApiInfo, &CompareSelectInferOutput}},
    {Le::Type, {&CompleteElewiseApiInfo, &CompareSelectInferOutput}},
    {Broadcast::Type, {&CompleteElewiseApiInfo, &BroadcastInferOutput}},
    {Sigmoid::Type, {&CompleteElewiseApiInfo, &ElemwiseBinaryInferOutput}},
    {Concat::Type, {&CompleteConcatApiInfo, &ConcatInferOutput}},

    {Where::Type, {&CompleteElewiseApiInfo, &ElemwiseTernaryInferOutput}},
    {Select::Type, {&CompleteElewiseApiInfo, &ElemwiseTernaryInferOutput}},
};

Status AscGraphInfoComplete::InferOutput(const ge::AscGraph &graph) {
  for (auto node : graph.GetAllNodes()) {
    auto it = kOpTypeToCompleter.find(node->GetType());
    GE_ASSERT_TRUE((it != kOpTypeToCompleter.end()), "InferOutput unsupported node name:[%s], type: [%s].",
                   node->GetNamePtr(), node->GetTypePtr());
    it->second.infer_output(node);
  }

  return ge::SUCCESS;
}

Status AscGraphInfoComplete::CompleteApiInfo(const ge::AscGraph &optimize_graph) {
  for (auto node : optimize_graph.GetAllNodes()) {
    auto it = kOpTypeToCompleter.find(node->GetType());
    GE_ASSERT_TRUE((it != kOpTypeToCompleter.end()), "CompleteApiInfo unsupported node name:[%s], type: [%s].",
                   node->GetNamePtr(), node->GetTypePtr());
    it->second.complete_api_info(node);
  }
  return ge::SUCCESS;
}

Status AscGraphInfoComplete::CompleteSizeVar(ge::AscGraph &graph) {
  std::unordered_set<ge::Expression, ge::HashSymbol> unique_symbols;
  auto axes = graph.GetAllAxis();
  for (auto &axis : axes) {
    std::vector<ge::Expression> expressions = axis->size.FreeSymbols();
    unique_symbols.insert(expressions.begin(), expressions.end());
  }
  for (auto symbol : unique_symbols) {
    graph.CreateSizeVar(symbol);
  }
  return ge::SUCCESS;
}
}  // namespace optimize
