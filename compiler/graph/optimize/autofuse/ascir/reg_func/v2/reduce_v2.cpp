/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "ascendc_ir.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace ge {
namespace ascir {

constexpr int32_t kFloatAlignSize = 8;
constexpr int32_t kPerformanceOptimization = 256;
const Expression kBlockSize = Symbol(32U);
const Expression kFloatTypeSize = Symbol(4U);
const Expression kHalfTypeSize = Symbol(2U);
const Expression kRepeatSize = Symbol(256U);
const Expression kB32ElemNumPerRepeat = Symbol(64U);
std::unordered_map<std::string, uint32_t> reduce_type_id{{"Mean", 0U},
                                                         {"Sum", 1U},
                                                         {"Prod", 2U},
                                                         {"Max", 3U},
                                                         {"Min", 4U},
                                                         {"Any", 5U},
                                                         {"All", 6U}};

static ge::AscGraphAttr *GetOrCreateGraphAttrsGroup(const ge::ComputeGraphPtr &graph) {
  GE_CHECK_NOTNULL_EXEC(graph, return nullptr;);
  auto attr = graph->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  GE_CHECK_NOTNULL_EXEC(attr, return nullptr;);
  return attr;
}

static Expression GetAlignSize(Expression in) {
  return sym::Align(in, kFloatAlignSize);
}

static Expression GetByteSize(Expression in) {
  return sym::Mul(in, ge::Symbol(sizeof(float)));
}

static bool IsNeedAccumulation(const ge::AscNode &node) {
  if (node.GetType() == "Sum" || node.GetType() == "Mean" || node.GetType() == "Prod") {
    return true;
  }
  return false;
}

Expression GetTypeSize (const DataType dataType) {
  if (dataType == DT_FLOAT) {
    return kFloatTypeSize;
  }
  if (dataType == DT_FLOAT16) {
    return kHalfTypeSize;
  }
  return Symbol(1U);
}

Expression FindClosestPowerOfTwo (Expression value) {
  Expression powerOfTwo = Symbol(1U);
  while (SymbolicUtils::StaticCheckGt(value, Symbol(1U)) == kTrue) {
    powerOfTwo = sym::Mul(powerOfTwo, Symbol(2U));
    value = sym::Div(value, Symbol(2U));
  }
  // 若因为符号化表达无法获取到tiling切分系数的值走不进上面的while循环，则暂时按最大空间来申请
  if (SymbolicUtils::StaticCheckGt(value, Symbol(1U)) == kUnknown) {
    return value;
  }
  return powerOfTwo;
}

inline void GetReduceCommonTmpSize(const std::vector<Expression> &shapeDims, const DataType &dataType, const bool isAr,
  const bool isReuseSource, Expression &apiTmpBufferSize) {
  const Expression first = shapeDims[0];
  const Expression last = shapeDims[shapeDims.size() - 1];
  if (isReuseSource) {
    apiTmpBufferSize = Symbol(0U);
    return;
  }
  if (isAr) {
    const Expression elePerBlk = sym::Div(kBlockSize, GetTypeSize(dataType));
    const Expression elePerRep = sym::Div(kRepeatSize, GetTypeSize(dataType));
    if (SymbolicUtils::StaticCheckLe(last, elePerBlk) == kTrue) {
      apiTmpBufferSize = Symbol(0U);
      return;
    }
    if (SymbolicUtils::StaticCheckLt(last, elePerRep) == kTrue) {
      apiTmpBufferSize = sym::Mul(sym::Mul(first, elePerBlk), GetTypeSize(dataType));
      return;
    }
    // 对于切R轴的模版，last轴的大小包含tiling切分系数，符号化表达的guard模式无法获取到对应的值，故前面两个分支均会判断失败，从而按最大的临时空间大小来申请
    apiTmpBufferSize = sym::Mul(sym::Mul(first, elePerRep), GetTypeSize(dataType));
    return;
  }
  Expression k = FindClosestPowerOfTwo(first);
  if (SymbolicUtils::StaticCheckEq(k, first) == kTrue && SymbolicUtils::StaticCheckGt(first, Symbol(1U)) == kTrue) {
    k = sym::Div(k, Symbol(2U));
  }
  apiTmpBufferSize = sym::Mul(k, sym::Mul(sym::Div(sym::Sub(sym::Add(sym::Mul(last, GetTypeSize(dataType)),
    kBlockSize), Symbol(1U)), kBlockSize), kBlockSize));
}

inline void GetReduceSumMeanTmpSize(const std::vector<Expression> &shapeDims, const bool isAr,
  const bool isReuseSource, Expression &apiTmpBufferSize) {
  const Expression first = shapeDims[0];
  const Expression last = shapeDims[shapeDims.size() - 1];
  if (isReuseSource) {
    apiTmpBufferSize = Symbol(0U);
    return;
  }
  const Expression elePerBlk = sym::Div(kBlockSize, kFloatTypeSize);
  if (isAr) {
    Expression k = FindClosestPowerOfTwo(last);
    if (SymbolicUtils::StaticCheckEq(k, last) == kTrue && SymbolicUtils::StaticCheckGt(first, Symbol(1U)) == kTrue) {
      k = sym::Div(k, Symbol(2U));
    }
    if (SymbolicUtils::StaticCheckLe(last, kB32ElemNumPerRepeat) == kTrue) {
      apiTmpBufferSize = Symbol(0U);
      return;
    }
    apiTmpBufferSize = sym::Mul(sym::Mul(first, k), kFloatTypeSize);
    return;
  }
  Expression k = FindClosestPowerOfTwo(first);
  const Expression padLast = sym::Mul(sym::Div(sym::Sub(sym::Add(last, elePerBlk), Symbol(1U)),
    elePerBlk), elePerBlk);
  if (SymbolicUtils::StaticCheckEq(k, first) == kTrue && SymbolicUtils::StaticCheckGt(first, Symbol(1U)) == kTrue) {
    k = sym::Div(k, Symbol(2U));
  }
  apiTmpBufferSize = sym::Mul(sym::Mul(k, padLast), kFloatTypeSize);
}

inline void GetReduceProdTmpSize(const std::vector<Expression> &shapeDims, const DataType &dataType, const bool isAr,
  const bool isReuseSource, Expression &apiTmpBufferSize) {
  const Expression first = shapeDims[0];
  const Expression last = shapeDims[shapeDims.size() - 1];
  if (isReuseSource) {
    apiTmpBufferSize = isAr ? kRepeatSize : Symbol(0U);
    return;
  }
  const Expression elePerBlk = sym::Div(kBlockSize, kFloatTypeSize);
  if (isAr) {
    Expression k = FindClosestPowerOfTwo(last);
    if (SymbolicUtils::StaticCheckEq(k, last) == kTrue && SymbolicUtils::StaticCheckGt(first, Symbol(1U)) == kTrue) {
      k = sym::Div(k, Symbol(2U));
    }
    const Expression blkAlignK = SymbolicUtils::StaticCheckGt(elePerBlk, k) == kTrue ? elePerBlk : k;
    if (SymbolicUtils::StaticCheckGt(elePerBlk, k) == kUnknown) {
      // 若因为符号化表达无法获取到tiling切分系数的值，则暂时按最大空间来申请
      apiTmpBufferSize = sym::Add(sym::Add(GetByteSize(sym::Mul(first, last)), Symbol(kPerformanceOptimization)), kBlockSize);
      return;
    }
    apiTmpBufferSize = sym::Add(sym::Mul(sym::Add(sym::Mul(first, elePerBlk), blkAlignK), kFloatTypeSize), kRepeatSize);
    return;
  }
  Expression k = FindClosestPowerOfTwo(first);
  if (SymbolicUtils::StaticCheckEq(k, first) == kTrue && SymbolicUtils::StaticCheckGt(first, Symbol(1U)) == kTrue) {
    k = sym::Div(k, Symbol(2U));;
  }
  apiTmpBufferSize = sym::Mul(k, sym::Mul(sym::Div(sym::Sub(sym::Add(sym::Mul(last, GetTypeSize(dataType)),
  kBlockSize), Symbol(1U)), kBlockSize), kBlockSize));
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcReduceTmpSizeV2(const ge::AscNode &node) {
  std::vector<std::unique_ptr<ge::TmpBufDesc>> tmp_buf_desc;
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  if (node_inputs.Size() <= 0) {
    return tmp_buf_desc;
  }

  if (node_outputs[0].attr.vectorized_strides.size() <= 0) {
    return tmp_buf_desc;
  }

  bool is_reuse_source = false;
  auto node_in_anchor = node.GetInDataAnchor(0);
  auto peer_out_anchor = node_in_anchor->GetPeerOutAnchor();
  const auto &in_node = std::dynamic_pointer_cast<ge::AscNode>(peer_out_anchor->GetOwnerNode());
  if (in_node->GetOutAllNodes().size() == 1UL) {
    is_reuse_source = true;
  }

  bool isAr = SymbolicUtils::StaticCheckEq(
                  node_outputs[0].attr.vectorized_strides.back(), sym::kSymbolZero) == TriBool::kTrue;
  auto attr = GetOrCreateGraphAttrsGroup(node.GetOwnerComputeGraph());

  ge::Expression r_in_ub_exp = ge::Symbol(1);
  ge::Expression a_in_ub_exp = ge::Symbol(1);
  for (size_t i = 0; i < node_outputs[0].attr.vectorized_strides.size(); i++) {
    uint64_t vectorized_axis_id = node_outputs[0].attr.vectorized_axis[i];
    ge::Expression tmp_exp = attr->axis[vectorized_axis_id]->size;
    if (i == node_outputs[0].attr.vectorized_strides.size() - 1) {
      tmp_exp = GetAlignSize(tmp_exp);
    }

    if (SymbolicUtils::StaticCheckEq(node_outputs[0].attr.vectorized_strides[i], sym::kSymbolZero) == TriBool::kTrue &&
        SymbolicUtils::StaticCheckEq(node_inputs[0].attr.vectorized_strides[i], sym::kSymbolZero) != TriBool::kTrue) {
      r_in_ub_exp = sym::Mul(r_in_ub_exp, tmp_exp);
    } else {
      a_in_ub_exp = sym::Mul(a_in_ub_exp, tmp_exp);
    }
  }

  Expression rFusedExpression = attr->axis[node.attr.sched.loop_axis]->size;
  const std::string node_type = node.GetType();
  Expression api_size = Symbol(0U);
  std::vector<Expression> shapeDims;
  if (isAr) {
    shapeDims = {a_in_ub_exp, r_in_ub_exp};
  } else {
    shapeDims = {r_in_ub_exp, a_in_ub_exp};
  }
  const auto node_dtype = node.GetOpDesc()->GetInputDesc(0U).GetDataType();
  switch (reduce_type_id[node_type]) {
    case 0U:
    case 1U:
      GetReduceSumMeanTmpSize(shapeDims, isAr, is_reuse_source, api_size);
      break;
    case 2U:
      GetReduceProdTmpSize(shapeDims, node_dtype, isAr, is_reuse_source, api_size);
      break;
    default:
      GetReduceCommonTmpSize(shapeDims, node_dtype, isAr, is_reuse_source, api_size);
      break;
  }
  if (!is_reuse_source) {
    TmpBufDesc desc1 = {api_size, -1};
    tmp_buf_desc.emplace_back(std::make_unique<ge::TmpBufDesc>(desc1));
  }
  // UB 间
  if (isAr) {
    a_in_ub_exp = GetAlignSize(a_in_ub_exp);
  }
  Expression ub_size = GetByteSize(a_in_ub_exp);
  TmpBufDesc desc2 = {ub_size, 0};
  tmp_buf_desc.emplace_back(std::make_unique<ge::TmpBufDesc>(desc2));

  return tmp_buf_desc;
}
}  // namespace ascir
}  // namespace ge