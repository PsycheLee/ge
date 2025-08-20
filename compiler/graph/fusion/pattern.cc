/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "external/ge/fusion/pattern.h"
#include "base/common/plugin/ge_util.h"
namespace ge {
namespace fusion {
class PatternImpl {
 public:
  explicit PatternImpl(Graph &&pattern_graph) : graph_(pattern_graph) {}

  const Graph &GetPatternGraph() const {
    return graph_;
  }

 private:
  Graph graph_;
};

Pattern::Pattern(Graph &&pattern_graph) {
  impl_ = ge::MakeUnique<PatternImpl>(std::move(pattern_graph));
}

Pattern::~Pattern() = default;

const Graph &Pattern::GetPatternGraph() const {
  if (impl_ == nullptr) {
    static Graph invalid_graph("invalid_graph");
    return invalid_graph;
  }
  return impl_->GetPatternGraph();
}
}  // namespace fusion
}  // namespace ge
