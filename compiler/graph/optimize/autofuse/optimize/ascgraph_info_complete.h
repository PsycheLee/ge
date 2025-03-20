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

#ifndef HINT_GRAPH_INFO_COMPLETE_H
#define HINT_GRAPH_INFO_COMPLETE_H

#include <cstdint>
#include "ascend_ir.h"
#include "ascgen_log.h"

namespace optimize {
class AscGraphInfoComplete {
 public:
  /**
   * 根据HintGraph，推导output的dtype和stride
   * @param [in,out] graph 原始图，推导dtype和stride
   */
  static Status InferOutput(const ge::AscGraph &graph);

  /**
   * 根据HintGraph，设置ImplGraph中的Api信息
   * @param [in,out] optimize_graph 优化后的图，同时也将api信息设置在这个图上
   */
  static Status CompleteApiInfo(const ge::AscGraph &optimize_graph);

  /**
   * 前端构图不会带上SizeVar，optimize入口推导原子变量
   */
  static Status CompleteSizeVar(ge::AscGraph &graph);
};
}  // namespace optimize

#endif  // HINT_GRAPH_INFO_COMPLETE_H
