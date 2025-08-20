/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_EXTERNAL_GE_FUSION_PATTERN_H_
#define INC_EXTERNAL_GE_FUSION_PATTERN_H_

#include <memory>
#include "graph/graph.h"

namespace ge {
namespace fusion {
class PatternImpl;
class Pattern {
 public:
  /**
   * 使用graph定义匹配pattern
   * @param pattern_graph
   */
  explicit Pattern(Graph &&pattern_graph);

  /**
   * 获取pattern中的pattern graph
   * @return
   */
  const Graph &GetPatternGraph() const;

  ~Pattern();

 private:
  std::unique_ptr<PatternImpl> impl_;
};
}  // namespace fusion
} // namespace ge

#endif  // INC_EXTERNAL_GE_FUSION_PATTERN_H_
