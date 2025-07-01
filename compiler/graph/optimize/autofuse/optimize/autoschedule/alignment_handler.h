/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_ALIGNMENT_HANDLE_H_
#define OPTIMIZE_ALIGNMENT_HANDLE_H_

#include "ascir.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "ascgen_log.h"

namespace optimize::autoschedule {
using AlignInferFunc = std::function<ge::Status(const ge::AscNodePtr &)>;
class AlignmentHandler {
  enum class AlignmentType : uint32_t {
    kUnAligned = 0U,  // 不需要对齐
    kAligned,         // 尾轴对齐
    kDiscontinuous,   // 尾轴非连续
  };

 public:
  AlignmentHandler() {
    InitAlignmentInferFunc();
  }
  // 暂不支持尾轴非连续的推导
  ge::Status AlignVectorizedStrides(const ascir::ImplGraph &impl_graph);

 private:
  void InitAlignmentInferFunc();
  ge::Status InferAlignmentForOneNode(const ge::AscNodePtr &node);
  // 当前tensor的对齐行为只会出现在尾轴,如果没有新的对齐行为或者类型,该函数不应该修改
  ge::Status SetVectorizedStridesForOneNode(const ge::AscNodePtr &node);
  // 反向推导对齐逻辑
  ge::Status BackPropagateAlignment(const ge::AscNodePtr &node, AlignmentType align_type);

  ge::Status DefaultAlignmentInferFunc(const ge::AscNodePtr &node, AlignmentType min_supported_type);
  ge::Status BroadcastAlignmentInferFunc(const ge::AscNodePtr &node);
  ge::Status ConcatAlignmentInferFunc(const ge::AscNodePtr &node);
  ge::Status EleWiseAlignmentInferFunc(const ge::AscNodePtr &node);
  ge::Status LoadAlignmentInferFunc(const ge::AscNodePtr &node);
  ge::Status StoreAlignmentInferFunc(const ge::AscNodePtr &node);

  std::unordered_map<const ge::AscTensorAttr *, AlignmentType> tensor_to_align_type_;
  std::map<ge::ComputeType, AlignInferFunc> compute_type_to_infer_func_;
};
}  // namespace optimize::autoschedule

#endif  // OPTIMIZE_ALIGNMENT_HANDLE_H_
