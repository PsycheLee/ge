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
#include "ascend_ir.h"

namespace ge {
namespace ascir {

constexpr int32_t kTwo = 2;
constexpr int32_t kFloatAlignSize = 8;
constexpr int32_t kPerformanceOptimization = 256;
constexpr int32_t kBlockSize = 32;

static ge::AscGraphAttr *GetOrCreateGraphAttrsGroup(const ge::ComputeGraphPtr &graph) {
  GE_CHECK_NOTNULL_EXEC(graph, return nullptr;);
  auto attr = graph->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  GE_CHECK_NOTNULL_EXEC(attr, return nullptr;);
  return attr;
}

inline Expression GetAlignSize(Expression in) {
  return sym::Align(in, kFloatAlignSize);
}

inline Expression GetByteSize(Expression in) {
  return sym::Mul(in, ge::Symbol(sizeof(float)));
}

bool IsNeedAccumulation(const ge::AscNode &node) {
  if (node.GetType() == "Sum" || node.GetType() == "Mean" || node.GetType() == "Prod") {
    return true;
  }
  return false;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcReduceTmpSize(const ge::AscNode &node) {
  std::vector<std::unique_ptr<ge::TmpBufDesc>> tmpBufDescs;
  AscNodeInputs nodeInputs = node.inputs;
  AscNodeOutputs nodeOutputs = node.outputs;
  if (nodeInputs.Size() <= 0) {
    return tmpBufDescs;
  }

  if (nodeOutputs[0].attr.vectorized_strides.size() <= 0) {
    return tmpBufDescs;
  }

  bool isAr = nodeOutputs[0].attr.vectorized_strides.back() == 0;
  auto attr = GetOrCreateGraphAttrsGroup(node.GetOwnerComputeGraph());

  ge::Expression rInUbExpression = ge::Symbol(1);
  ge::Expression aInUbExpression = ge::Symbol(1);
  for (size_t i = 0; i < nodeOutputs[0].attr.vectorized_strides.size(); i++) {
    uint64_t vectorizedAxisId = nodeOutputs[0].attr.vectorized_axis[i];
    ge::Expression tmpExpression = attr->axis[vectorizedAxisId]->size;
    if (i == nodeOutputs[0].attr.vectorized_strides.size() - 1) {
      tmpExpression = GetAlignSize(tmpExpression);
    }

    if (nodeOutputs[0].attr.vectorized_strides[i] == ge::Symbol(0) &&
        nodeInputs[0].attr.vectorized_strides[i] != ge::Symbol(0)) {
      rInUbExpression = sym::Mul(rInUbExpression, tmpExpression);
    } else {
      aInUbExpression = sym::Mul(aInUbExpression, tmpExpression);
    }
  }

  ge::Expression rFusedExpression = attr->axis[node.attr.sched.loop_axis]->size;
  if (IsNeedAccumulation(node)) {
    // 二分累加整尾块折叠部分  a.UB * r.UB
    ge::Expression a1Size = GetByteSize(sym::Mul(aInUbExpression, rInUbExpression));
    if (node.GetType() == "Prod") {
      a1Size = sym::Add(a1Size, ge::Symbol(kPerformanceOptimization));
    }
    a1Size = sym::Mul(a1Size, ge::Symbol(kTwo));
    if (isAr) {
      a1Size = sym::Add(a1Size, ge::Symbol(kBlockSize));
    }
    ge::TmpBufDesc desc2 = {a1Size, -1};
    tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc2));

    // UB间二分累加部分 rFused
    ge::Expression a3Size = sym::Log(rFusedExpression, ge::Symbol(kTwo));
    a3Size = sym::Add(a3Size, ge::Symbol(1));

    if (isAr) {
      aInUbExpression = GetAlignSize(aInUbExpression);
    }
    a3Size = GetByteSize(sym::Mul(a3Size, aInUbExpression));
    ge::TmpBufDesc desc3 = {a3Size, 0};
    tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc3));
  } else {
    // 高阶api部分 先按照最大的申请
    ge::Expression a1Size = GetByteSize(sym::Mul(aInUbExpression, rInUbExpression));
    ge::TmpBufDesc desc1 = {a1Size, -1};
    tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc1));

    // UB 间
    if (isAr) {
      aInUbExpression = GetAlignSize(aInUbExpression);
    }
    ge::Expression a2Size = GetByteSize(aInUbExpression);
    ge::TmpBufDesc desc2 = {a2Size, 0};
    tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc2));
  }

  return tmpBufDescs;
}
}  // namespace ascir
}  // namespace ge