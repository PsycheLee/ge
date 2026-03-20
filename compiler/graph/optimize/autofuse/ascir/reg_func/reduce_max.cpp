/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ascendc_ir.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "defalut_reg_func.h"

namespace ge {
namespace ascir {

// Constants for int32_t ReduceMax
constexpr int32_t kInt32Bytes = 4;
constexpr int32_t kInt32ElemPerBlk = 8;       // ONE_BLK_SIZE / INT32_BYTES = 32 / 4 = 8
constexpr int32_t kBrcbTmpSize = 288;         // 32 bytes prep + 256 bytes Brcb output

static ge::AscGraphAttr *GetOrCreateGraphAttrsGroup(const ge::ComputeGraphPtr &graph) {
  GE_CHECK_NOTNULL_EXEC(graph, return nullptr;);
  auto attr = graph->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  GE_CHECK_NOTNULL_EXEC(attr, return nullptr;);
  return attr;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcReduceMaxTmpSize(const ge::AscNode &node) {
  std::vector<std::unique_ptr<ge::TmpBufDesc>> tmp_buf_desc;
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;

  if (node_inputs.Size() <= 0) {
    return tmp_buf_desc;
  }

  // Only handle int32 data type
  auto data_type = node_inputs[0].attr.dtype;
  if (data_type != ge::DT_INT32) {
    // Non-int32 types use default tmp size (native vcgmax supports float/half)
    return CalcDefaultTmpSize(node);
  }

  if (node_outputs[0].attr.vectorized_strides.size() <= 0) {
    return tmp_buf_desc;
  }

  // Determine AR/RA mode
  // AR: Reduce along last axis (output stride for last axis is 0)
  // RA: Reduce along first axis (output stride for first axis is 0)
  bool isAr = SymbolicUtils::StaticCheckEq(
                  node_outputs[0].attr.vectorized_strides.back(), sym::kSymbolZero) == TriBool::kTrue;
  
  auto attr = GetOrCreateGraphAttrsGroup(node.GetOwnerComputeGraph());

  // Get first and last dimension sizes
  // For 2D input [first, last]:
  // - first: size of axis[0]
  // - last: size of axis[1]
  ge::Expression first_exp = attr->axis[0]->size;
  ge::Expression last_exp = attr->axis[1]->size;

  if (isAr) {
    // AR mode: Reduce along last axis [first, last] -> [first]
    // Tmp buffer: first * 32 + 288 bytes
    // - first * 32: store each row's intermediate results (first * 8 elements * 4 bytes)
    // - 288: Brcb work buffer
    ge::Expression tmp_size = sym::Add(
        sym::Mul(first_exp, ge::Symbol(kInt32ElemPerBlk * kInt32Bytes)),  // first * 32
        ge::Symbol(kBrcbTmpSize));                                        // + 288
    
    GELOGD("Node %s[%s] ReduceMax AR mode int32 tmp buffer size: first * 32 + 288",
           node.GetTypePtr(), node.GetNamePtr());
    
    ge::TmpBufDesc desc = {tmp_size, -1};
    tmp_buf_desc.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
  } else {
    // RA mode: Reduce along first axis [first, last] -> [last]
    // Tmp buffer: k * padLast * 32 + 288 bytes
    // - k = ceil(log2(first)): number of binary reduction steps
    // - padLast = ceil(last / 8) * 8: aligned last dimension
    // - k * padLast * 32: workspace for binary reduction
    // - 288: Brcb work buffer for final reduction
    
    // For simplicity, use a conservative upper bound:
    // k <= 32 (assuming first <= 2^32)
    // padLast <= last + 7 (alignment overhead)
    // So we use: first * (last + 7) * 4 + 288 as upper bound
    // But for practical purposes, use: first/2 * padLast * 32 + 288
    
    // Conservative estimate: assume k ~ log2(first), padLast ~ (last + 7) / 8 * 8
    // Use input size as upper bound for RA mode
    const auto input_size = GetInputSize(node_inputs);
    
    // RA mode needs: binary reduction workspace + Brcb buffer
    // Upper bound: input_size * sizeof(int32_t) + 288
    ge::Expression tmp_size = sym::Add(
        sym::Mul(input_size, ge::Symbol(kInt32Bytes)),  // input elements * 4 bytes
        ge::Symbol(kBrcbTmpSize));                      // + 288 for Brcb
    
    GELOGD("Node %s[%s] ReduceMax RA mode int32 tmp buffer size: input_size * 4 + 288",
           node.GetTypePtr(), node.GetNamePtr());
    
    ge::TmpBufDesc desc = {tmp_size, -1};
    tmp_buf_desc.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
  }

  return tmp_buf_desc;
}

}  // namespace ascir
}  // namespace ge
