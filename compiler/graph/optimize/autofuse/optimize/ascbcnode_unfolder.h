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

#ifndef __ASCBCNODE_UNFOLDER_H__
#define __ASCBCNODE_UNFOLDER_H__

#include <cstdint>
#include <functional>

#include "ascend_ir.h"
#include "ge_common/ge_api_types.h"
#include "node.h"
namespace ge {
using AscGraphPtr = std::shared_ptr<ge::AscGraph>;

class AscbcNodeUnfolder {
 public:
  static std::int32_t UnfoldAscbcNodes(ge::AscGraph &graph);

 private:
  static std::int32_t UnfoldAscbcNode(const ge::AscNodePtr &ascbc_node, ge::AscGraph &target_graph);
  static std::int32_t TransferInControlEdges(const std::set<ge::NodePtr> &src_nodes, const ge::NodePtr &target_node);
  static std::int32_t MergeInputNodes(const ge::ComputeGraphPtr &graph, const ge::NodePtr &target_node);
  static std::int32_t MergeNetOutputNode(const ge::ComputeGraphPtr &graph, const ge::NodePtr &target_node);
};
}  // namespace ge

#endif  // __ASCBCNODE_UNFOLDER_H__
